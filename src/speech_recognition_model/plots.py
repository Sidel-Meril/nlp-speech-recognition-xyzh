"""Evaluation charts shared by stage 03 (per trial) and stage 05.

``save_plots`` writes five PNGs into one directory:

- ``accuracy_by_ngram_<split>.png``: exact-match accuracy at each n-gram order,
  with 95% Wilson intervals.
- ``accuracy_vs_dataset_size_<split>.png``: accuracy against training sentences,
  one line per n-gram order, with 95% Wilson intervals and the scored model ringed.
- ``perplexity_by_ngram_<split>.png``: mean reference perplexity at each order,
  with 95% normal-approximation intervals of the mean.
- ``perplexity_distributions_<split>.png``: log10 perplexity of selected and
  rejected candidates.
- ``error_categories_<split>.png``: misses by edit type.

Every chart follows ``.claude/rules/figure-editorial.md``. It is one 300 dpi PNG
with a sans-serif font, units on each quantitative axis, the sample size, and a
caption under the axes that states the data, the aggregation, the interval
method, and any excluded values. N-gram orders keep one Okabe–Ito colour each,
and lines and histograms also differ by marker or line style, so no distinction
depends on colour alone.
"""

from __future__ import annotations

import math
import textwrap
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

# Okabe–Ito blue, orange, bluish green: distinguishable under common colour-vision deficiencies.
SERIES = ("#0072B2", "#E69F00", "#009E73")
MARKERS = ("o", "s", "^")
LINESTYLES = ("-", "--", ":")
TEXT = "#191919"
TEXT_MUTED = "#555555"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
DPI = 300
Z95 = 1.959963984540054
CAPTION_WIDTH = 105
DODGE_LOG10 = 0.03
PLOT_NAMES = (
    "accuracy_by_ngram",
    "accuracy_vs_dataset_size",
    "perplexity_by_ngram",
    "perplexity_distributions",
    "error_categories",
)
_SPLITS = {
    "test": "held-out Ukrainian ASR n-best utterances",
    "train": "synthetic n-best rows built from the training sentences",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    }
)


def plot_paths(plots_dir: Path, split: str = "test") -> dict[str, Path]:
    """File for each chart name."""
    return {name: plots_dir / f"{name}_{split}.png" for name in PLOT_NAMES}


def save_plots(
    metrics: dict[str, object],
    samples: Sequence[dict[str, object]],
    plots_dir: Path,
    *,
    size_points: Sequence[dict[str, object]],
    current: dict[str, object],
    split: str = "test",
) -> dict[str, Path]:
    """Write all five charts for one scored split. Returns the written paths.

    ``size_points`` rows have ``ngram``, ``n_sentences`` and ``accuracy``, each
    scored on the same utterances as ``metrics``. ``current`` is the same shape
    for the model being scored.
    """
    paths = plot_paths(plots_dir, split)
    plots_dir.mkdir(parents=True, exist_ok=True)
    n = int(metrics["n_samples"])
    accuracy_by_ngram(metrics["accuracy_by_ngram"], paths["accuracy_by_ngram"], n=n, split=split)
    accuracy_vs_dataset_size(
        size_points, current, paths["accuracy_vs_dataset_size"], n=n, split=split
    )
    perplexity_by_ngram(
        metrics["perplexity_by_ngram"], samples, paths["perplexity_by_ngram"], split=split
    )
    perplexity_distributions(samples, paths["perplexity_distributions"], split=split)
    error_categories(metrics["error_counts"], n, paths["error_categories"], split=split)
    return paths


def wilson_interval(proportion: float, n: int) -> tuple[float, float]:
    """95% Wilson score interval for a proportion observed on ``n`` trials."""
    if n <= 0:
        return (math.nan, math.nan)
    z2 = Z95**2
    centre = (proportion + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * math.sqrt(proportion * (1 - proportion) / n + z2 / (4 * n**2)) / (1 + z2 / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean_interval(values: Sequence[float]) -> tuple[float, float]:
    """95% normal-approximation interval of the mean: mean ± 1.96 standard errors."""
    array = np.asarray(values, dtype=float)
    if len(array) < 2:
        return (math.nan, math.nan)
    mean = float(array.mean())
    half = Z95 * float(array.std(ddof=1)) / math.sqrt(len(array))
    return (mean - half, mean + half)


def accuracy_by_ngram(
    by_order: dict[str, float | None], path: Path, *, n: int, split: str = "test"
) -> None:
    fig, ax = _figure(grid=False)
    intervals = {
        order: wilson_interval(value, n) for order, value in by_order.items() if value is not None
    }
    _order_bars(ax, by_order, intervals, value_format="{:.3f}")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("exact-match accuracy (proportion of utterances)")
    caption = (
        f"Share of {n:,} {_population(split)} whose lowest-perplexity candidate equals the "
        "reference, when every word is scored with only n - 1 words of history. "
        "Error bars: 95% Wilson score intervals. n/a: order above the model's own order."
    )
    _finish(fig, ax, "Exact-match accuracy by n-gram order", path, caption)


def perplexity_by_ngram(
    by_order: dict[str, float | None],
    samples: Sequence[dict[str, object]],
    path: Path,
    *,
    split: str = "test",
) -> None:
    fig, ax = _figure(grid=False)
    intervals: dict[str, tuple[float, float]] = {}
    excluded: dict[str, int] = {}
    for order, value in by_order.items():
        if value is None:
            continue
        raw = [sample["perplexity_by_ngram"].get(order) for sample in samples]
        finite = _finite(raw)
        intervals[order] = mean_interval(finite)
        excluded[order] = len(raw) - len(finite)
    tops = [high for _, high in intervals.values() if math.isfinite(high)]
    if tops:
        ax.set_ylim(0, max(tops) * 1.15)
    _order_bars(ax, by_order, intervals, value_format="{:,.0f}")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_ylabel("mean reference perplexity (per word)")
    dropped = sum(excluded.values())
    caption = (
        f"Arithmetic mean, over {len(samples):,} {_population(split)}, of the reference "
        "transcript's per-word perplexity 10^(-log10 P / words) at each order. "
        "Error bars: 95% normal-approximation intervals (mean ± 1.96 SE). "
        f"Non-finite perplexities excluded: {dropped:,}. "
        "n/a: order above the model's own order."
    )
    _finish(fig, ax, "Mean reference perplexity by n-gram order", path, caption)


def accuracy_vs_dataset_size(
    points: Sequence[dict[str, object]],
    current: dict[str, object],
    path: Path,
    *,
    n: int,
    split: str = "test",
) -> None:
    fig, ax = _figure(grid=True)
    rows = [*points, current]
    orders = sorted({int(row["ngram"]) for row in rows})
    # Shift each order sideways on the log axis so the error bars do not hide each other.
    dodge = {
        order: 10 ** (DODGE_LOG10 * (index - (len(orders) - 1) / 2))
        for index, order in enumerate(orders)
    }
    for order in orders:
        line = sorted(
            {
                int(row["n_sentences"]): float(row["accuracy"])
                for row in rows
                if int(row["ngram"]) == order
            }.items()
        )
        xs = np.asarray([size for size, _ in line], dtype=float) * dodge[order]
        ys = np.asarray([value for _, value in line], dtype=float)
        bounds = np.asarray([wilson_interval(value, n) for value in ys])
        slot = (order - 1) % len(SERIES)
        ax.errorbar(
            xs,
            ys,
            yerr=np.vstack([ys - bounds[:, 0], bounds[:, 1] - ys]),
            color=SERIES[slot],
            linestyle=LINESTYLES[slot],
            linewidth=1.8,
            marker=MARKERS[slot],
            markersize=7,
            markeredgecolor=SURFACE,
            markeredgewidth=1.2,
            elinewidth=1.0,
            capsize=3,
            label=f"{order}-gram",
        )
    ax.plot(
        [int(current["n_sentences"]) * dodge[int(current["ngram"])]],
        [float(current["accuracy"])],
        linestyle="none",
        marker="o",
        markersize=16,
        markerfacecolor="none",
        markeredgecolor=TEXT,
        markeredgewidth=1.5,
        label="selected model",
    )
    ax.set_xscale("log")
    ax.set_xlabel("training sentences (count, log10 scale)")
    ax.set_ylabel("exact-match accuracy (proportion of utterances)")
    ax.legend(
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0.0,
    )
    ax.margins(x=0.08, y=0.1)
    caption = (
        f"Each point is one KenLM model trained on that many sentences and scored on the same "
        f"{n:,} {_population(split)}. Error bars: 95% Wilson score intervals. Ring: the model "
        "this report scores. Orders are drawn slightly apart along x (factor "
        f"{10**DODGE_LOG10:.2f} per order) so their error bars stay visible. Points share the "
        "evaluation utterances, so they are not independent samples."
    )
    _finish(fig, ax, "Exact-match accuracy vs. training-corpus size", path, caption)


def perplexity_distributions(
    samples: Sequence[dict[str, object]], path: Path, *, split: str = "test"
) -> None:
    fig, ax = _figure(grid=False)
    raw_selected = [sample["perplexity_selected"] for sample in samples]
    raw_rejected = [value for sample in samples for value in sample["perplexity_rejected"]]
    selected = _log10(raw_selected)
    rejected = _log10(raw_rejected)
    both = np.concatenate([selected, rejected]) if len(selected) + len(rejected) else []
    if len(both):
        bins = np.linspace(float(np.min(both)), float(np.max(both)) + 1e-9, 40)
        for values, color, style, label in (
            (rejected, SERIES[1], "--", f"rejected candidates (n={len(rejected):,})"),
            (selected, SERIES[0], "-", f"selected candidates (n={len(selected):,})"),
        ):
            if len(values):
                ax.hist(values, bins=bins, density=True, color=color, alpha=0.25)
                ax.hist(
                    values,
                    bins=bins,
                    density=True,
                    histtype="step",
                    color=color,
                    linestyle=style,
                    linewidth=1.8,
                    label=label,
                )
    ax.set_xlabel("log10 per-word perplexity (dimensionless)")
    ax.set_ylabel("probability density (per log10 unit)")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    dropped = len(raw_selected) + len(raw_rejected) - len(selected) - len(rejected)
    caption = (
        f"Per-word perplexity of the candidate chosen for each of {len(samples):,} "
        f"{_population(split)} and of every candidate not chosen. Both histograms share 40 "
        "equal-width bins and are normalized to unit area. Rejected candidates come several "
        "per utterance, so they are not independent observations. "
        f"Non-finite or non-positive perplexities excluded: {dropped:,}."
    )
    _finish(fig, ax, "Perplexity of selected vs. rejected candidates", path, caption)


def error_categories(
    error_counts: dict[str, int], n_samples: int, path: Path, *, split: str = "test"
) -> None:
    fig, ax = _figure(grid=False)
    items = sorted(error_counts.items(), key=lambda item: item[1])
    labels = [name for name, _ in items]
    counts = [int(count) for _, count in items]
    bars = ax.barh(labels, counts, color=SERIES[0], height=0.6)
    for bar, count in zip(bars, counts, strict=True):
        share = count / n_samples if n_samples else 0.0
        ax.annotate(
            f"{count:,} ({share:.1%})",
            (bar.get_width(), bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=9,
        )
    misses = sum(counts)
    ax.set_xlim(left=0)
    ax.set_xlabel("misses (count of utterances)")
    ax.set_ylabel("edit from reference to selected")
    ax.margins(x=0.25)
    if not counts:
        ax.text(0.5, 0.5, "no misses", transform=ax.transAxes, ha="center", color=TEXT_MUTED)
    caption = (
        f"{misses:,} of {n_samples:,} {_population(split)} where the selected candidate differs "
        "from the reference, grouped by the edit that turns the reference into it: one word "
        "dropped (deletion), one word added (insertion), same words reordered "
        "(transposition), same length with different words (substitution), anything else "
        "(other). Percentages are shares of all utterances."
    )
    _finish(fig, ax, "Misses by edit type", path, caption)


def _population(split: str) -> str:
    return _SPLITS.get(split, f"{split} utterances")


def _order_bars(
    ax: plt.Axes,
    by_order: dict[str, float | None],
    intervals: dict[str, tuple[float, float]],
    *,
    value_format: str,
) -> None:
    orders = sorted(by_order, key=int)
    for order in orders:
        value = by_order[order]
        slot = (int(order) - 1) % len(SERIES)
        x = f"{order}-gram"
        if value is None:
            ax.bar(x, 0.0, width=0.55)
            ax.annotate(
                "n/a",
                (x, 0.0),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=TEXT_MUTED,
                fontsize=9,
            )
            continue
        low, high = intervals.get(order, (math.nan, math.nan))
        has_interval = math.isfinite(low) and math.isfinite(high)
        ax.bar(
            x,
            value,
            width=0.55,
            color=SERIES[slot],
            yerr=[[value - low], [high - value]] if has_interval else None,
            error_kw={"ecolor": TEXT, "elinewidth": 1.0, "capsize": 4},
        )
        ax.annotate(
            value_format.format(value),
            (x, high if has_interval else value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=TEXT,
            fontsize=9,
        )
    ax.set_xlabel("n-gram order")


def _finite(values: Sequence[float | None]) -> list[float]:
    return [float(v) for v in values if v is not None and math.isfinite(v)]


def _log10(values: Sequence[float | None]) -> np.ndarray:
    positive = [v for v in _finite(values) if v > 0]
    return np.log10(np.asarray(positive, dtype=float))


def _figure(*, grid: bool) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_MUTED)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.yaxis.label.set_color(TEXT_MUTED)
    ax.xaxis.label.set_color(TEXT_MUTED)
    ax.yaxis.label.set_fontsize(9)
    ax.xaxis.label.set_fontsize(9)
    if grid:
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _finish(fig: plt.Figure, ax: plt.Axes, title: str, path: Path, caption: str) -> None:
    """Title above, wrapped caption below everything the axes draw, one 300 dpi PNG."""
    ax.set_title(title, loc="left", color=TEXT, fontsize=11, fontweight="bold")
    renderer = fig.canvas.get_renderer()
    box = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
    fig.text(
        box.x0,
        box.y0 - 0.03,
        textwrap.fill(caption, CAPTION_WIDTH, break_on_hyphens=False),
        ha="left",
        va="top",
        color=TEXT_MUTED,
        fontsize=7.5,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
