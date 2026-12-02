"""N-best scoring: per-sample rows, aggregated metrics, and typical errors.

``score_model`` takes a model and a validation table and returns JSON-ready
``{"metrics": ..., "samples": [...]}``. The table needs ``candidate_*``
columns, ``gold_slot``, ``sentence_id``, and ``domain``. Every sample is
scored with the full model and again at each n-gram order in ``n_grams``
(history truncated to ``n - 1`` words). Orders above the model order are
``None``.

Aggregated metrics:

- ``accuracy``: exact-match accuracy of the selected candidate.
- ``roc_auc``: whether the reference outranks the other candidates.
- ``candidate_logprob``: mean log10 probability of the selected candidate.
- ``candidate_perplexity``: mean perplexity of the selected candidate.
- ``accuracy_by_ngram``: exact-match accuracy when selecting at order n.
- ``perplexity_by_ngram``: mean reference perplexity at order n.
- ``error_counts``: misses by edit type.
- ``runtime_seconds``: wall-clock time to score every sample, including the
  rescoring at each order in ``n_grams``.
- ``runtime_ms_per_sample``: ``runtime_seconds`` per sample, in milliseconds.
- ``memory_peak_mb``: peak resident memory of the whole process (MiB) after
  scoring. It includes the KenLM model, which ``tracemalloc`` would not see,
  and everything the process loaded before scoring. ``None`` where the
  platform does not report it.
- ``memory_rss_mb``: resident memory of the process (MiB) when scoring ends.
- ``memory_scoring_mb``: growth of resident memory during scoring (MiB),
  measured from just before the first sample. It is 0 when scoring allocates
  nothing new.
- ``gpu_memory_mb``: device memory this process holds on GPU 0 (MiB) when
  scoring ends, for a model that runs on a GPU. It is read from
  ``nvidia-smi --query-compute-apps``. Where that shows no per-process figure
  (Windows WDDM), it is the GPU's used memory minus ``gpu_baseline_mb``, which
  the caller reads with ``gpu_memory_used_mb`` before loading the model.
  ``None`` without ``nvidia-smi``, or with neither figure.
"""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from speech_recognition_model.model import KenLMModel

N_GRAMS = (1, 2, 3)
_ERROR_FIELDS = (
    "sentence_id",
    "domain",
    "reference",
    "selected",
    "error_type",
    "perplexity_reference",
    "perplexity_selected",
)


def exact_match_accuracy(references: Sequence[str], selected: Sequence[str]) -> float:
    """Share of samples whose selected candidate equals the reference."""
    if not references:
        raise ValueError("accuracy needs at least one sample")
    hits = sum(left == right for left, right in zip(references, selected, strict=True))
    return float(hits / len(references))


def candidate_logprob(logprobs: Sequence[float | None]) -> float | None:
    """Mean log10 probability over the finite values."""
    return _mean(logprobs)


def candidate_perplexity(perplexities: Sequence[float | None]) -> float | None:
    """Mean perplexity over the finite values."""
    return _mean(perplexities)


def accuracy_by_ngram(
    samples: Sequence[dict[str, object]], n_grams: Sequence[int] = N_GRAMS
) -> dict[str, float | None]:
    """Exact-match accuracy when candidates are picked at each n-gram order."""
    result: dict[str, float | None] = {}
    for n in n_grams:
        hits = [sample["correct_by_ngram"][str(n)] for sample in samples]
        scored = [hit for hit in hits if hit is not None]
        result[str(n)] = float(sum(scored) / len(scored)) if scored else None
    return result


def perplexity_by_ngram(
    samples: Sequence[dict[str, object]], n_grams: Sequence[int] = N_GRAMS
) -> dict[str, float | None]:
    """Mean reference perplexity at each n-gram order."""
    return {
        str(n): _mean([sample["perplexity_by_ngram"][str(n)] for sample in samples])
        for n in n_grams
    }


def error_type(reference: str, selected: str) -> str:
    """Name the edit that turned the reference into the selected candidate."""
    if selected == reference:
        return "exact"
    ref = reference.split()
    hyp = selected.split()
    # First mismatch; a one-token deletion/insertion must happen here.
    at = next(
        (index for index, (left, right) in enumerate(zip(ref, hyp)) if left != right),
        min(len(ref), len(hyp)),
    )
    if len(ref) == len(hyp) + 1 and ref[at + 1 :] == hyp[at:]:
        return "deletion"
    if len(hyp) == len(ref) + 1 and hyp[at + 1 :] == ref[at:]:
        return "insertion"
    if len(ref) == len(hyp) and ref != hyp and sorted(ref) == sorted(hyp):
        return "transposition"
    if len(ref) == len(hyp):
        return "substitution"
    return "other"


def score_model(
    model: KenLMModel,
    data: pd.DataFrame,
    n_grams: Sequence[int] = N_GRAMS,
    *,
    gpu_baseline_mb: float | None = None,
) -> dict[str, object]:
    """Score every n-best row of ``data``; return aggregated metrics and samples.

    ``gpu_baseline_mb`` is GPU 0's used memory before the model was loaded. It is
    only needed where ``nvidia-smi`` has no per-process figure.
    """
    if data.empty:
        raise ValueError("score_model needs at least one sample")
    candidate_cols = _candidate_columns(data)
    own = model.order
    samples: list[dict[str, object]] = []
    rank_y: list[int] = []
    rank_score: list[float] = []
    rows = data.loc[:, [*candidate_cols, "gold_slot", "sentence_id", "domain"]]
    rss_before = rss_memory_mb()
    started = time.perf_counter()
    for row in rows.itertuples(index=False):
        candidates = [str(text) for text in row[: len(candidate_cols)]]
        gold = int(row.gold_slot)
        choice, scores = model.select_best(candidates)
        reference = candidates[gold]
        selected = candidates[choice]
        correct_by_ngram: dict[str, bool | None] = {}
        perplexity_at: dict[str, float | None] = {}
        for n in n_grams:
            if own is not None and n > own:
                correct_by_ngram[str(n)] = None
                perplexity_at[str(n)] = None
                continue
            pick, at_n = (choice, scores) if n == own else model.select_best(candidates, n)
            correct_by_ngram[str(n)] = candidates[pick] == reference
            perplexity_at[str(n)] = _finite(at_n[gold])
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
                "correct_by_ngram": correct_by_ngram,
                "perplexity_by_ngram": perplexity_at,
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


def rss_memory_mb() -> float | None:
    """Current resident memory of this process in MiB, or ``None`` if unavailable."""
    if sys.platform == "win32":
        counters = _memory_counters()
        return None if counters is None else float(counters.WorkingSetSize / 2**20)
    try:
        fields = Path("/proc/self/statm").read_text(encoding="utf-8").split()
    except OSError:
        return None
    return float(int(fields[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20)


def gpu_memory_used_mb() -> float | None:
    """Used memory on GPU 0 across every process, in MiB, or ``None`` without a GPU."""
    lines = _nvidia_smi("--query-gpu=memory.used", "-i", "0")
    try:
        return float(lines[0])
    except (IndexError, ValueError):
        return None


def gpu_process_memory_mb(baseline_mb: float | None = None) -> float | None:
    """Device memory held by this process, in MiB.

    Uses the per-process row from ``nvidia-smi``. Without one, returns the GPU's
    used memory minus ``baseline_mb``. ``None`` when neither is available, or
    when no baseline is given and this process holds no device memory.
    """
    pid = str(os.getpid())
    for line in _nvidia_smi("--query-compute-apps=pid,used_memory"):
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 2 and fields[0] == pid:
            try:
                return float(fields[1])
            except ValueError:
                break
    if baseline_mb is None:
        return None
    used = gpu_memory_used_mb()
    return None if used is None else float(max(used - baseline_mb, 0.0))


def _nvidia_smi(*query: str) -> list[str]:
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        completed = subprocess.run(
            ["nvidia-smi", *query, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if completed.returncode != 0:
        return []
    return [line for line in completed.stdout.splitlines() if line.strip()]


def peak_memory_mb() -> float | None:
    """Peak resident memory of this process in MiB, or ``None`` if unavailable."""
    if sys.platform == "win32":
        return _peak_working_set_mb()
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes.
    scale = 1 if sys.platform == "darwin" else 1024
    return float(peak * scale / 2**20)


def typical_errors(samples: Sequence[dict[str, object]], k: int = 12) -> list[dict[str, object]]:
    """The ``k`` misses with the largest reference-minus-selected perplexity gap."""

    def gap(sample: dict[str, object]) -> float:
        reference = sample["perplexity_reference"]
        chosen = sample["perplexity_selected"]
        if reference is None or chosen is None:
            return 0.0
        return float(reference) - float(chosen)

    misses = sorted((s for s in samples if not s["correct"]), key=gap, reverse=True)
    return [{field: sample[field] for field in _ERROR_FIELDS} for sample in misses[:k]]


def _candidate_columns(data: pd.DataFrame) -> list[str]:
    columns = sorted(
        (str(name) for name in data.columns if str(name).startswith("candidate_")),
        key=lambda name: int(name.removeprefix("candidate_")),
    )
    if not columns:
        raise ValueError("validation data has no candidate_* columns")
    return columns


def _mean(values: Sequence[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(value)]
    return float(sum(finite) / len(finite)) if finite else None


def _finite(value: float) -> float | None:
    if math.isfinite(value):
        return float(value)
    return None


def _roc_auc(labels: list[int], scores: list[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _memory_counters() -> _ProcessMemoryCounters | None:
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    query = kernel32.K32GetProcessMemoryInfo
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_ulong]
    if not query(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return counters


def _peak_working_set_mb() -> float | None:
    counters = _memory_counters()
    return None if counters is None else float(counters.PeakWorkingSetSize / 2**20)
