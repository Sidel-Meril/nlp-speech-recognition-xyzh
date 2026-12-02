"""Stage 06: rescore the held-out n-best list with Qwen and compare it with KenLM.

Not a DVC stage. It needs ``uv sync --extra qwen`` and, for useful speed, a CUDA
build of ``llama-cpp-python``. Run it after stage 05.

Classical side: stage 05 writes KenLM's ``reports/evaluation_test.json`` and
``reports/samples_test.jsonl``. This stage reads them and does not rescore KenLM.

LLM side: a local Qwen3.5-4B GGUF (``unsloth/Qwen3.5-4B-GGUF`` at ``Q4_K_M``,
about 2.7 GB) scores every candidate of ``data/ua_asr_hypotheses_500.jsonl``.
Candidates use the same ``transform_text`` normalization as KenLM. A candidate's
log probability is the sum of its token log probabilities after a short fixed
prompt, plus one closing newline token, which plays the part of KenLM's ``</s>``.
Perplexity is per word, ``10 ** (-log10 P / n_words)``, as in KenLM. The selected
candidate has the lowest perplexity. ``score_llm`` mirrors ``metrics.score_model``:
the metrics and per-sample rows have the same keys, and accuracy, ROC AUC and
error types are defined the same way for both models. An LLM has no n-gram
order, so ``accuracy_by_ngram`` and ``perplexity_by_ngram`` (and their
per-sample counterparts) are ``null`` at every order.

Measured for each model:

- accuracy: exact-match accuracy of the selected candidate (plus ``roc_auc``).
- inference speed: ``runtime_ms_per_sample``, the wall-clock scoring time per
  utterance. Model loading is excluded and reported as ``load_seconds``. KenLM's
  figure from stage 05 also includes its rescoring at orders 1-3.
- memory usage: as in ``metrics.score_model``. ``memory_peak_mb`` is peak process
  RSS, ``memory_rss_mb`` is RSS when scoring ends, ``memory_scoring_mb`` is RSS
  growth while scoring, and ``gpu_memory_mb`` is this process's device memory
  (Qwen weights, KV cache and buffers). ``model_size_mb`` is the size of the
  model files on disk.

Outputs: Qwen metrics, one JSON line per utterance, a comparison JSON
(per-model metrics, deltas, and agreement counts), and
``reports/plots/kenlm_vs_llm_test.png``.

Every layer goes on the GPU when this ``llama-cpp-python`` build can offload. Set
``SPEECH_LLM_REPO`` and ``SPEECH_LLM_GGUF`` to use another GGUF, and
``SPEECH_LLM_GPU_LAYERS`` to change how many layers are offloaded.

Usage::

    python src/speech_recognition_model/06_llm_eval.py \
        --test data/ua_asr_hypotheses_500.jsonl \
        --kenlm-metrics reports/evaluation_test.json \
        --kenlm-samples reports/samples_test.jsonl --kenlm-dir models/kenlm \
        --llm-metrics reports/llm_evaluation_test.json \
        --llm-samples reports/llm_samples_test.jsonl \
        --comparison reports/llm_comparison_test.json --plots reports/plots
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import textwrap
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from speech_recognition_model.config import ROOT  # noqa: E402
from speech_recognition_model.metrics import (  # noqa: E402
    N_GRAMS,
    accuracy_by_ngram,
    candidate_logprob,
    candidate_perplexity,
    error_type,
    exact_match_accuracy,
    gpu_memory_used_mb,
    gpu_process_memory_mb,
    peak_memory_mb,
    perplexity_by_ngram,
    rss_memory_mb,
)
from speech_recognition_model.plots import (  # noqa: E402
    DPI,
    SURFACE,
    TEXT,
    TEXT_MUTED,
    wilson_interval,
)
from speech_recognition_model.utils import load_ua_asr_hypotheses  # noqa: E402

logger = logging.getLogger("06_llm_eval")

GGUF_REPO = "unsloth/Qwen3.5-4B-GGUF"
GGUF_FILE = "Qwen3.5-4B-Q4_K_M.gguf"
# Prompt + the longest kept sentence (60 words). Logits for every position are
# kept, so this also sets the size of the host logits buffer.
N_CTX = 384
PROMPT = "Речення українською мовою:\n"
END = "\n"
PLOT_NAME = "kenlm_vs_llm_test.png"
# Okabe-Ito reddish purple and vermillion: kept apart from the n-gram order colours
# in plots.SERIES, so a model never shares a colour with an order.
MODEL_COLORS = ("#CC79A7", "#D55E00")
MODEL_HATCH = "//"
_LN10 = math.log(10)


class CausalLMScorer:
    """Rescore sentences with a causal LM. Subclasses provide ``_logprob``.

    ``logprob`` is log10 P of the sentence and its end token, cached by text so
    the extra calls ``score_llm`` makes on the reference and selected
    candidates cost nothing. An empty sentence has log probability ``-inf``.
    """

    order: int | None = None

    def __init__(self) -> None:
        self._cache: dict[str, float] = {}

    def logprob(self, sent: str, order: int | None = None) -> float:
        del order
        cached = self._cache.get(sent)
        if cached is None:
            cached = self._logprob(sent) if sent.split() else -math.inf
            self._cache[sent] = cached
        return cached

    def perplexity(self, sent: str, order: int | None = None) -> float:
        """``10 ** (-log10 P / N)`` with ``N`` the number of words, as in KenLM."""
        words = sent.split()
        logprob = self.logprob(sent, order)
        if not words or not math.isfinite(logprob):
            return math.inf
        return 10 ** (-logprob / len(words))

    def select_best(
        self, candidates: list[str], order: int | None = None
    ) -> tuple[int, list[float]]:
        """Index of the lowest perplexity. Ties keep the earlier candidate."""
        scores = [self.perplexity(candidate, order) for candidate in candidates]
        best = min(range(len(scores)), key=lambda index: (scores[index], index))
        return best, scores

    def _logprob(self, sent: str) -> float:
        raise NotImplementedError


class QwenScorer(CausalLMScorer):
    """Qwen GGUF through ``llama-cpp-python`` with logits for every position."""

    def __init__(self, llm: object, path: Path) -> None:
        super().__init__()
        self.llm = llm
        self.path = path
        self._prompt = self._tokens(PROMPT)
        self._end = self._tokens(END)

    @classmethod
    def load(cls) -> QwenScorer:
        """Download the GGUF once into the Hugging Face cache and load it."""
        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama, llama_supports_gpu_offload

        repo = os.getenv("SPEECH_LLM_REPO") or GGUF_REPO
        filename = os.getenv("SPEECH_LLM_GGUF") or GGUF_FILE
        path = Path(hf_hub_download(repo_id=repo, filename=filename))
        offload = bool(getattr(llama_supports_gpu_offload(), "value", llama_supports_gpu_offload()))
        layers = gpu_layers(offload)
        if not offload:
            logger.warning("this llama-cpp-python build has no GPU offload; scoring on the CPU")
        logger.info("loading %s with n_gpu_layers=%s", filename, layers)
        llm = Llama(
            model_path=str(path),
            n_gpu_layers=layers,
            n_ctx=N_CTX,
            n_batch=N_CTX,
            logits_all=True,
            # Read the weights instead of mapping the file, so offloaded layers do
            # not stay resident in host RAM and inflate the memory figures.
            use_mmap=offload and layers == 0,
            verbose=False,
        )
        return cls(llm, path)

    def _tokens(self, text: str) -> list[int]:
        return list(self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=False))  # type: ignore[attr-defined]

    def _logprob(self, sent: str) -> float:
        start = len(self._prompt)
        tokens = [*self._prompt, *self._tokens(sent), *self._end]
        if len(tokens) > N_CTX:
            raise ValueError(f"{len(tokens)} tokens do not fit n_ctx={N_CTX}: {sent[:60]}")
        llm = self.llm
        llm.reset()  # type: ignore[attr-defined]
        llm.eval(tokens)  # type: ignore[attr-defined]
        # Row i holds the logits that predict token i + 1.
        logits = np.asarray(llm.scores[start - 1 : len(tokens) - 1], dtype=np.float64)  # type: ignore[attr-defined]
        peak = logits.max(axis=1, keepdims=True)
        log_norm = peak[:, 0] + np.log(np.exp(logits - peak).sum(axis=1))
        targets = np.asarray(tokens[start:])
        natural = logits[np.arange(len(targets)), targets] - log_norm
        return float(natural.sum() / _LN10)


def score_llm(
    model: CausalLMScorer,
    data: pd.DataFrame,
    n_grams: Sequence[int] = N_GRAMS,
    *,
    gpu_baseline_mb: float | None = None,
) -> dict[str, object]:
    """``metrics.score_model`` for an LLM: the same metrics and sample keys.

    Every candidate is scored once with the full model. The n-gram fields keep
    their ``n_grams`` keys and are ``null``, because an LLM has no order to
    truncate. ``gpu_baseline_mb`` is GPU 0's used memory before the model was
    loaded. It is only needed where ``nvidia-smi`` has no per-process figure.
    """
    if data.empty:
        raise ValueError("score_llm needs at least one sample")
    candidate_cols = _candidate_columns(data)
    samples: list[dict[str, object]] = []
    rank_y: list[int] = []
    rank_score: list[float] = []
    rows = data.loc[:, [*candidate_cols, "gold_slot", "sentence_id", "domain"]]
    no_order: dict[str, None] = {str(n): None for n in n_grams}
    rss_before = rss_memory_mb()
    started = time.perf_counter()
    for row in rows.itertuples(index=False):
        candidates = [str(text) for text in row[: len(candidate_cols)]]
        gold = int(row.gold_slot)
        choice, scores = model.select_best(candidates)
        reference = candidates[gold]
        selected = candidates[choice]
        samples.append(
            {
                "sentence_id": int(row.sentence_id),
                "domain": str(row.domain),
                "reference": reference,
                "selected": selected,
                "gold_slot": gold,
                "pred_slot": choice,
                "correct": selected == reference,
                "error_type": error_type(reference, selected),
                "logprob_reference": _finite(model.logprob(reference)),
                "logprob_selected": _finite(model.logprob(selected)),
                "perplexity_reference": _finite(scores[gold]),
                "perplexity_selected": _finite(scores[choice]),
                "perplexity_rejected": [
                    _finite(value) for index, value in enumerate(scores) if index != choice
                ],
                "correct_by_ngram": dict(no_order),
                "perplexity_by_ngram": dict(no_order),
            }
        )
        for index, value in enumerate(scores):
            rank_y.append(1 if index == gold else 0)
            rank_score.append(-value if math.isfinite(value) else -1e12)
    runtime = time.perf_counter() - started
    rss_after = rss_memory_mb()
    misses = Counter(str(sample["error_type"]) for sample in samples if not sample["correct"])
    metrics = {
        "accuracy": exact_match_accuracy(
            [str(sample["reference"]) for sample in samples],
            [str(sample["selected"]) for sample in samples],
        ),
        "roc_auc": _roc_auc(rank_y, rank_score),
        "candidate_logprob": candidate_logprob([s["logprob_selected"] for s in samples]),
        "candidate_perplexity": candidate_perplexity([s["perplexity_selected"] for s in samples]),
        "accuracy_by_ngram": accuracy_by_ngram(samples, n_grams),
        "perplexity_by_ngram": perplexity_by_ngram(samples, n_grams),
        "error_counts": dict(misses),
        "n_samples": len(samples),
        "runtime_seconds": float(runtime),
        "runtime_ms_per_sample": float(1000 * runtime / len(samples)),
        "memory_peak_mb": peak_memory_mb(),
        "memory_rss_mb": rss_after,
        "memory_scoring_mb": (
            None
            if rss_before is None or rss_after is None
            else float(max(rss_after - rss_before, 0.0))
        ),
        "gpu_memory_mb": gpu_process_memory_mb(gpu_baseline_mb),
    }
    return {"metrics": metrics, "samples": samples}


def _candidate_columns(data: pd.DataFrame) -> list[str]:
    columns = sorted(
        (str(name) for name in data.columns if str(name).startswith("candidate_")),
        key=lambda name: int(name.removeprefix("candidate_")),
    )
    if not columns:
        raise ValueError("validation data has no candidate_* columns")
    return columns


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _roc_auc(labels: list[int], scores: list[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def gpu_layers(supports_offload: bool) -> int:
    """All layers on the GPU when the build can offload. ``SPEECH_LLM_GPU_LAYERS`` overrides."""
    raw = os.getenv("SPEECH_LLM_GPU_LAYERS", "").strip()
    if raw:
        return int(raw)
    return -1 if supports_offload else 0


def directory_size_mb(path: Path | None) -> float | None:
    """Size of a file, or of every file under a directory, in MiB."""
    if path is None or not path.exists():
        return None
    files = [path] if path.is_file() else [item for item in path.rglob("*") if item.is_file()]
    return float(sum(item.stat().st_size for item in files) / 2**20)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def agreement(
    kenlm_samples: Sequence[dict[str, object]], llm_samples: Sequence[dict[str, object]]
) -> dict[str, int]:
    """Utterances both models get right, only one gets right, or neither does."""
    kenlm = {int(sample["sentence_id"]): sample for sample in kenlm_samples}
    counts = {"both_correct": 0, "kenlm_only": 0, "llm_only": 0, "neither": 0, "same_pick": 0}
    for sample in llm_samples:
        other = kenlm.get(int(sample["sentence_id"]))
        if other is None:
            raise ValueError(f"sentence_id {sample['sentence_id']} is not in the KenLM samples")
        if other["reference"] != sample["reference"]:
            raise ValueError(f"sentence_id {sample['sentence_id']} has a different reference")
        hit_kenlm, hit_llm = bool(other["correct"]), bool(sample["correct"])
        if hit_kenlm and hit_llm:
            counts["both_correct"] += 1
        elif hit_kenlm:
            counts["kenlm_only"] += 1
        elif hit_llm:
            counts["llm_only"] += 1
        else:
            counts["neither"] += 1
        counts["same_pick"] += int(other["pred_slot"] == sample["pred_slot"])
    return counts


def _summary(metrics: dict[str, object]) -> dict[str, object]:
    fields = (
        "accuracy",
        "roc_auc",
        "runtime_ms_per_sample",
        "memory_peak_mb",
        "memory_rss_mb",
        "memory_scoring_mb",
        "gpu_memory_mb",
        "model_size_mb",
        "load_seconds",
        "n_samples",
    )
    return {field: metrics.get(field) for field in fields}


def _ratio(numerator: object, denominator: object) -> float | None:
    if not isinstance(numerator, int | float) or not isinstance(denominator, int | float):
        return None
    return float(numerator / denominator) if denominator else None


def compare(
    kenlm_metrics: dict[str, object],
    llm_metrics: dict[str, object],
    kenlm_samples: Sequence[dict[str, object]],
    llm_samples: Sequence[dict[str, object]],
) -> dict[str, object]:
    """Per-model accuracy, speed and memory, their deltas, and agreement counts.

    The accuracy delta for KenLM is taken over the utterances Qwen scored, so a
    ``--limit`` run compares the same rows.
    """
    scored = {int(sample["sentence_id"]) for sample in llm_samples}
    subset = [sample for sample in kenlm_samples if int(sample["sentence_id"]) in scored]
    kenlm_accuracy = sum(bool(sample["correct"]) for sample in subset) / len(subset)
    kenlm = {**_summary(kenlm_metrics), "accuracy_on_llm_rows": float(kenlm_accuracy)}
    llm = _summary(llm_metrics)
    llm_memory = (llm["memory_peak_mb"] or 0.0) + (llm["gpu_memory_mb"] or 0.0)
    return {
        "kenlm": kenlm,
        "llm": llm,
        "accuracy_delta": float(llm["accuracy"]) - float(kenlm_accuracy),
        "slowdown": _ratio(llm["runtime_ms_per_sample"], kenlm["runtime_ms_per_sample"]),
        "memory_ratio": _ratio(llm_memory, kenlm["memory_peak_mb"]),
        "model_size_ratio": _ratio(llm["model_size_mb"], kenlm["model_size_mb"]),
        "agreement": agreement(subset, llm_samples),
    }


def mcnemar_exact_p(only_first: int, only_second: int) -> float | None:
    """Two-sided exact McNemar p-value from the two discordant counts (binomial, p = 0.5)."""
    n = only_first + only_second
    if n == 0:
        return None
    tail = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def plot_comparison(comparison: dict[str, object], path: Path, llm_label: str) -> None:
    """Accuracy, time per utterance and peak memory: KenLM next to the LLM.

    Follows ``.claude/rules/figure-editorial.md``: one 300 dpi PNG, panels a-c,
    units on every axis, 95% Wilson intervals and an exact McNemar test for
    accuracy, model colours distinct from the n-gram order colours, a hatch on
    the LLM bars, and a caption that states what each panel measured.
    """
    kenlm, llm = comparison["kenlm"], comparison["llm"]
    pairs = comparison["agreement"]
    n = int(llm["n_samples"])
    labels = ("KenLM", llm_label)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), gridspec_kw={"wspace": 0.45})
    fig.patch.set_facecolor(SURFACE)
    for ax in axes:
        _style(ax)

    ax = axes[0]
    accuracy = [float(kenlm["accuracy_on_llm_rows"]), float(llm["accuracy"])]
    bounds = [wilson_interval(value, n) for value in accuracy]
    _model_bars(ax, labels, accuracy, bounds=bounds)
    _value_labels(ax, labels, [high for _, high in bounds], accuracy, "{:.3f}")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("exact-match accuracy (proportion of utterances)")
    p_value = mcnemar_exact_p(int(pairs["kenlm_only"]), int(pairs["llm_only"]))
    if p_value is not None:
        ax.text(
            0.5,
            1.0,
            f"McNemar exact p = {p_value:.1e}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            color=TEXT_MUTED,
            fontsize=7.5,
        )
    _panel(ax, "a", "Accuracy")

    ax = axes[1]
    speed = [float(kenlm["runtime_ms_per_sample"]), float(llm["runtime_ms_per_sample"])]
    _model_bars(ax, labels, speed)
    ax.set_yscale("log")
    ax.set_ylim(min(speed) / 4, max(speed) * 6)
    _value_labels(ax, labels, speed, speed, _ms_label)
    ax.set_ylabel("scoring time per utterance (ms, log10 scale)")
    _panel(ax, "b", "Inference time")

    ax = axes[2]
    ram = [float(kenlm["memory_peak_mb"] or 0.0), float(llm["memory_peak_mb"] or 0.0)]
    vram = [float(kenlm.get("gpu_memory_mb") or 0.0), float(llm["gpu_memory_mb"] or 0.0)]
    _model_bars(ax, labels, ram)
    ax.bar(
        labels,
        vram,
        bottom=ram,
        width=0.55,
        color=SURFACE,
        edgecolor=[MODEL_COLORS[0], MODEL_COLORS[1]],
        hatch="xx",
        linewidth=1.2,
    )
    totals = [host + device for host, device in zip(ram, vram, strict=True)]
    texts = [
        f"{host:,.0f}" if not device else f"{host:,.0f} + {device:,.0f}"
        for host, device in zip(ram, vram, strict=True)
    ]
    for x, top, text in zip(labels, totals, texts, strict=True):
        ax.annotate(
            text,
            (x, top),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=TEXT,
            fontsize=8.5,
        )
    ax.set_ylim(0, max(totals) * 1.18)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_ylabel("peak memory (MiB)")
    ax.legend(
        handles=[
            matplotlib.patches.Patch(facecolor=TEXT_MUTED, label="RAM (peak RSS)"),
            matplotlib.patches.Patch(
                facecolor=SURFACE, edgecolor=TEXT_MUTED, hatch="xx", label="GPU memory"
            ),
        ],
        frameon=False,
        fontsize=7.5,
        labelcolor=TEXT,
        # Empty space above the short KenLM bar, clear of the value labels.
        loc="center left",
        bbox_to_anchor=(0.0, 0.55),
    )
    _panel(ax, "c", "Memory")

    fig.suptitle(
        f"KenLM vs. {llm_label} for ASR n-best rescoring",
        x=0.01,
        ha="left",
        y=1.04,
        color=TEXT,
        fontsize=12,
        fontweight="bold",
    )
    on_gpu = bool(llm["gpu_memory_mb"])
    caption = (
        f"Both models rescore the same {n:,} held-out Ukrainian ASR n-best utterances and pick "
        f"the candidate with the lowest per-word perplexity. Diagonal hatching marks {llm_label} "
        "in every panel. (a) Exact-match accuracy; error bars are 95% Wilson score intervals. "
        "The McNemar exact test compares the paired picks: "
        f"KenLM alone right on {pairs['kenlm_only']:,}, "
        f"{llm_label} alone on {pairs['llm_only']:,}, both on {pairs['both_correct']:,}, "
        f"neither on {pairs['neither']:,}. "
        "(b) Wall-clock scoring time divided by utterances, from one run, so no interval is "
        "shown; model loading is excluded. KenLM ran on the CPU and its time also includes "
        "rescoring at n-gram orders 1-3. "
        f"{llm_label} ({llm.get('model_size_mb') or 0:,.0f} MiB {'GGUF' if on_gpu else 'model'}) "
        f"ran {'with its layers on the GPU' if on_gpu else 'on the CPU'}. "
        "(c) Peak resident memory of the scoring process (filled bar) plus the GPU memory the "
        "process held after scoring (cross-hatched, white), single measurements. "
        "The two stages ran as separate processes, "
        "so each bar includes its own interpreter and libraries."
    )
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in axes]
    bottom = min(box.y0 for box in boxes)
    left = min(box.x0 for box in boxes)
    x0, y0 = fig.transFigure.inverted().transform((left, bottom))
    fig.text(
        x0,
        y0 - 0.04,
        textwrap.fill(caption, 175, break_on_hyphens=False),
        ha="left",
        va="top",
        color=TEXT_MUTED,
        fontsize=7.5,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_MUTED)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.yaxis.label.set_color(TEXT_MUTED)
    ax.yaxis.label.set_fontsize(8.5)


def _panel(ax: plt.Axes, letter: str, title: str) -> None:
    ax.set_title(title, loc="left", color=TEXT, fontsize=10, pad=12)
    ax.text(
        -0.28,
        1.08,
        letter,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        color=TEXT,
        va="bottom",
    )


def _model_bars(
    ax: plt.Axes,
    labels: Sequence[str],
    values: Sequence[float],
    *,
    bounds: Sequence[tuple[float, float]] | None = None,
) -> None:
    yerr = None
    if bounds is not None:
        yerr = [
            [value - low for value, (low, _) in zip(values, bounds, strict=True)],
            [high - value for value, (_, high) in zip(values, bounds, strict=True)],
        ]
    bars = ax.bar(
        labels,
        values,
        width=0.55,
        color=MODEL_COLORS,
        yerr=yerr,
        error_kw={"ecolor": TEXT, "elinewidth": 1.0, "capsize": 4},
    )
    bars[1].set_hatch(MODEL_HATCH)
    bars[1].set_edgecolor(SURFACE)


def _ms_label(value: float) -> str:
    """Three significant figures: one timing run does not support more."""
    return f"{value:,.0f}" if value >= 100 else f"{value:.3g}"


def _value_labels(
    ax: plt.Axes,
    labels: Sequence[str],
    anchors: Sequence[float],
    values: Sequence[float],
    fmt: str | Callable[[float], str],
) -> None:
    for x, anchor, value in zip(labels, anchors, values, strict=True):
        ax.annotate(
            fmt(value) if callable(fmt) else fmt.format(value),
            (x, anchor),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=TEXT,
            fontsize=9,
        )


def run(
    test_path: Path,
    kenlm_metrics_path: Path,
    kenlm_samples_path: Path,
    llm_metrics_path: Path,
    llm_samples_path: Path,
    comparison_path: Path,
    plots_dir: Path,
    *,
    kenlm_dir: Path | None = None,
    limit: int | None = None,
    scorer: CausalLMScorer | None = None,
    llm_label: str = "Qwen3.5-4B",
) -> dict[str, object]:
    """Score ``test_path`` with the LLM, then compare it with stage 05's KenLM report."""
    frame = load_ua_asr_hypotheses(test_path)
    if limit is not None:
        frame = frame.head(limit)
    gpu_baseline = gpu_memory_used_mb() if scorer is None else None
    started = time.perf_counter()
    model = QwenScorer.load() if scorer is None else scorer
    load_seconds = time.perf_counter() - started
    scored = score_llm(model, frame, gpu_baseline_mb=gpu_baseline)
    metrics = dict(scored["metrics"])
    model_path = getattr(model, "path", None)
    metrics.update(
        {
            "model": llm_label,
            "model_file": None if model_path is None else Path(model_path).name,
            "load_seconds": float(load_seconds),
            "model_size_mb": directory_size_mb(None if model_path is None else Path(model_path)),
            "n_test": int(len(frame)),
        }
    )
    samples = scored["samples"]
    _write(llm_metrics_path, metrics)
    _write_jsonl(llm_samples_path, samples)

    kenlm_metrics = json.loads(kenlm_metrics_path.read_text(encoding="utf-8"))
    kenlm_metrics.setdefault("model_size_mb", directory_size_mb(kenlm_dir))
    kenlm_metrics.setdefault("gpu_memory_mb", None)
    comparison = compare(kenlm_metrics, metrics, _read_jsonl(kenlm_samples_path), samples)
    _write(comparison_path, comparison)
    plot_comparison(comparison, plots_dir / PLOT_NAME, llm_label)
    logger.info(
        "accuracy kenlm=%.3f llm=%.3f | ms/utt kenlm=%.3g llm=%.3g | -> %s",
        comparison["kenlm"]["accuracy_on_llm_rows"],
        metrics["accuracy"],
        comparison["kenlm"]["runtime_ms_per_sample"],
        metrics["runtime_ms_per_sample"],
        comparison_path,
    )
    return comparison


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="06_llm_eval", description=__doc__)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--kenlm-metrics", type=Path, required=True)
    parser.add_argument("--kenlm-samples", type=Path, required=True)
    parser.add_argument("--kenlm-dir", type=Path, default=None)
    parser.add_argument("--llm-metrics", type=Path, required=True)
    parser.add_argument("--llm-samples", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--plots", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="score only the first N rows")
    args = parser.parse_args(argv)
    run(
        args.test,
        args.kenlm_metrics,
        args.kenlm_samples,
        args.llm_metrics,
        args.llm_samples,
        args.comparison,
        args.plots,
        kenlm_dir=args.kenlm_dir,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
