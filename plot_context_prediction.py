"""Render the row-level context comparison from frozen, portable evidence."""

import argparse
from pathlib import Path

import matplotlib

from runtime import ROOT, digest, fingerprint, read, require

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

SELECTION = {
    "A": "Label-blind sample",
    "B": "Independent label-blind sample",
    "C": "Prevalence-stratified",
}
INK = "#183043"
MUTED = "#334b5d"
POSITIVE = "#286778"
NEGATIVE = "#c3d3dc"
RULE = "#dce5ea"


def load_contexts():
    """Check the artifact hashes and reconcile the stored row probabilities."""
    inventories = ("INPUTS.sha256", "EVIDENCE.sha256")
    checksums = dict(
        (path, checksum)
        for inventory in inventories
        for checksum, path in (
            line.split(maxsplit=1) for line in (ROOT / inventory).read_text().splitlines()
        )
    )

    def checked_read(path):
        artifact = ROOT / path
        require(digest(artifact) == checksums[path], f"Checksum differs for {path}")
        return read(artifact)

    study = checked_read("inputs/study.json")
    contract = checked_read("evidence/contract.json")
    execution = checked_read("evidence/execution.json")
    row_id = contract["row_id"]
    require(
        row_id == execution["row_id"] == study["smoke_row_id"]
        and contract["design_sha256"] == fingerprint(study)
        and contract["schema_sha256"] == study["schema_sha256"]
        and execution["execution_sha256"] == fingerprint(contract),
        "Study and execution contract differ",
    )

    contexts = []
    for arm, selection in SELECTION.items():
        context = study["contexts"][arm]
        prediction = execution["contexts"][arm]
        scored, = (
            row for row in checked_read(f"evidence/scored-{arm}.json")
            if row["id"] == row_id
        )
        probability = prediction["probability"]
        require(
            prediction["context"] == contract["pins"][arm]
            and prediction["context"]["uri"] == context["uri"]
            and 0 <= probability == scored["probability"] <= 1,
            f"Context lineage or row probability differs for {arm}",
        )
        total = len(context["ids"])
        positive = context["positive"]
        require(0 <= positive <= total, f"Invalid class counts for {arm}")
        contexts.append((arm, selection, total, positive, probability))
    return row_id, contexts


def draw_context(ax, x, arm, selection, total, positive, probability):
    ax.text(x, 4.75, f"Context {arm}", fontsize=17, fontweight="bold")
    ax.text(x, 4.41, selection, fontsize=12, color=MUTED)
    ax.text(x, 4.00, f"{total} labeled examples", fontsize=11, color=MUTED)

    columns, pitch, size = 25, 0.125, 0.105
    for index in range(total):
        row, column = divmod(index, columns)
        color = POSITIVE if index < positive else NEGATIVE
        ax.add_patch(Rectangle((x + column * pitch, 3.72 - row * pitch),
                               size, size, facecolor=color, linewidth=0))

    for offset, color, label in (
        (0, POSITIVE, f"{positive} positive"),
        (1.54, NEGATIVE, f"{total - positive} negative"),
    ):
        ax.add_patch(Rectangle((x + offset, 2.25), 0.12, 0.12,
                               facecolor=color, linewidth=0))
        ax.text(x + offset + 0.19, 2.31, label, va="center", fontsize=11)

    ax.hlines(2.04, x, x + 3.105, color=RULE, linewidth=0.9)
    ax.text(x, 1.41, f"{probability:.2%}", fontsize=33, fontweight="bold", color=POSITIVE)
    ax.text(x, 1.13, "Predicted probability of income > $50K",
            fontsize=11, color=MUTED, parse_math=False)


def render(output_dir, row_id, contexts):
    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "svg.fonttype": "path",
        "svg.hashsalt": "context-to-prediction",
    }):
        fig = plt.figure(figsize=(12, 7.05), facecolor="white")
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 12), ylim=(-0.8, 6.25))
        ax.set_axis_off()
        ax.text(0.50, 5.79, "Same model. Same observation. Different context.",
                fontsize=23, fontweight="bold")
        ax.text(0.50, 5.39, "TabICLv2 · Adult Income", fontsize=13, color=MUTED)

        for x, context in zip((0.50, 4.45, 8.40), contexts, strict=True):
            draw_context(ax, x, *context)

        b_center, c_center = 4.45 + 3.105 / 2, 8.40 + 3.105 / 2
        ax.plot((b_center, b_center, c_center, c_center), (0.96, 0.83, 0.83, 0.96),
                color=POSITIVE, linewidth=1.1)
        ax.text((b_center + c_center) / 2, 0.55,
                "Identical class balance. Different predictions.",
                ha="center", color=POSITIVE, fontsize=13, fontweight="bold")

        ax.add_patch(Rectangle((0.50, -0.30), 11.0, 0.60,
                               facecolor="#f0f5f7", linewidth=0))
        ax.text(0.69, 0, "Held constant", va="center", fontsize=11, fontweight="bold")
        for x, label in (
            (2.11, "TabICLv2 checkpoint"),
            (4.36, f"Evaluation observation (row {row_id})"),
            (7.73, "Feature schema"),
            (9.49, "Inference configuration"),
        ):
            ax.text(x, 0, label, va="center", fontsize=10, color=MUTED)

        ax.text(0.50, -0.59, "Grids show class composition only. Square positions do not reflect actual row order.",
                fontsize=9, color=MUTED)

        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / "context-to-prediction.png", dpi=300)
        fig.savefig(output_dir / "context-to-prediction.svg", metadata={"Date": None})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs/figures")
    args = parser.parse_args()
    render(args.output_dir, *load_contexts())


if __name__ == "__main__":
    main()
