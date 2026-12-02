"""Reference figure that passes the supplied scientific-figure editorial checks.

Illustrative missingness audit using the values supplied in the example.
Percentages are retained as supplied; raw missing-value counts were not provided.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parent

NON_NULLABLE = "#0072B2"  # Wong palette: blue
NULLABLE = "#E69F00"      # Wong palette: orange


def build() -> plt.Figure:
    fields = ["Entity key", "Event time", "Subject key", "Measure", "Value"]
    missing_pct = [0.0, 0.0, 4.2, 0.8, 1.5]
    nullable = [False, False, True, False, True]
    n_rows = 1200

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    # Letter page, one-inch margins: the audit PDF text column is about 6.5 in.
    fig_w = 6.5
    caption = (
        f"Figure 1. Missing-record percentage by field (n = {n_rows} rows). "
        "Blue denotes non-nullable fields; orange denotes nullable fields. "
        "Zero values are measured complete fields (shown with a tick and 0.0 label). "
        "Measure has 0.8% missing values despite being non-nullable. "
        "No imputation is represented. Source fields: entity, event time, subject, measure, value. "
        "Filter: all contracted rows. Grouping: one missingness rate per field. "
        "Percentages are the supplied, rounded values; raw missing counts were not provided."
    )
    wrapped = textwrap.wrap(caption, width=105)
    # Caption band, then the x-axis label, then the bars. Kept separate so the
    # caption does not run through "Missing records (%)".
    caption_in = len(wrapped) * 9 / 72 + 0.10
    axis_label_in = 0.42
    fig_h = 2.15 + axis_label_in + caption_in
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    colours = [NULLABLE if is_nullable else NON_NULLABLE for is_nullable in nullable]
    bars = ax.barh(
        fields,
        missing_pct,
        color=colours,
        edgecolor="black",
        linewidth=0.45,
        height=0.62,
        zorder=2,
    )

    # A zero-length bar is invisible. Mark zero observations explicitly and
    # label every value so zero is distinguishable from missing/unplotted data.
    for bar, value in zip(bars, missing_pct, strict=True):
        y = bar.get_y() + bar.get_height() / 2
        if value == 0:
            ax.scatter([0], [y], marker="|", s=55, linewidths=1.1, color="black", zorder=4)
            label_x = 0.07
        else:
            label_x = value + 0.07
        ax.text(label_x, y, f"{value:.1f}", va="center", ha="left", fontsize=6)

    ax.set_xlim(0, 5.0)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xlabel("Missing records (%)")
    ax.set_ylabel("Field")
    ax.tick_params(axis="both", direction="out", length=3, width=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Empty corner above the short top bar. The lower-right corner sits on the axis.
    ax.legend(
        handles=[
            Patch(facecolor=NON_NULLABLE, edgecolor="black", label="Non-nullable"),
            Patch(facecolor=NULLABLE, edgecolor="black", label="Nullable"),
        ],
        frameon=False,
        loc="upper right",
    )

    fig.suptitle(
        "Figure 1. Three fields contain missing values",
        fontsize=8,
        x=0.02,
        ha="left",
    )
    fig.text(0.02, 0.03, "\n".join(wrapped), ha="left", va="bottom", fontsize=6.5)
    fig.subplots_adjust(
        left=0.16,
        right=0.98,
        top=0.90,
        bottom=(caption_in + axis_label_in) / fig_h,
    )
    return fig


def main() -> None:
    fig = build()
    fig.savefig(OUT / "good-plot.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
