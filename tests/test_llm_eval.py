from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Keys of metrics.score_model output, which score_llm mirrors.
SCORE_MODEL_METRICS = {
    "accuracy",
    "roc_auc",
    "candidate_logprob",
    "candidate_perplexity",
    "accuracy_by_ngram",
    "perplexity_by_ngram",
    "error_counts",
    "n_samples",
    "runtime_seconds",
    "runtime_ms_per_sample",
    "memory_peak_mb",
    "memory_rss_mb",
    "memory_scoring_mb",
    "gpu_memory_mb",
}
SCORE_MODEL_SAMPLE = {
    "sentence_id",
    "domain",
    "reference",
    "selected",
    "gold_slot",
    "pred_slot",
    "correct",
    "error_type",
    "logprob_reference",
    "logprob_selected",
    "perplexity_reference",
    "perplexity_selected",
    "perplexity_rejected",
    "correct_by_ngram",
    "perplexity_by_ngram",
}
STAGE = runpy.run_path(str(ROOT / "src" / "speech_recognition_model" / "06_llm_eval.py"))
_ROWS = [
    {
        "utt_id": "ua_title_0000",
        "reference": "сьогодні гарна погода у місті",
        "hypotheses": [
            "сьогодні гарна погода в місті",
            "сьогодні гарна погода у місті",
            "сьогодні гарна погода у мисті",
        ],
    },
    {
        "utt_id": "ua_title_0001",
        "reference": "київ є столицею україни",
        "hypotheses": ["київ є столицею україни", "київ є столицею вкраїни", ""],
    },
]
_KNOWN = {"сьогодні", "гарна", "погода", "у", "місті", "київ", "є", "столицею", "україни"}


class FakeScorer(STAGE["CausalLMScorer"]):
    """Every unknown word costs 3 in log10; a known one costs 1."""

    path = None

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def _logprob(self, sent: str) -> float:
        self.calls += 1
        return -float(sum(1 if word in _KNOWN else 3 for word in sent.split())) - 1.0


def _kenlm_reports(tmp_path: Path) -> tuple[Path, Path]:
    metrics = tmp_path / "evaluation_test.json"
    metrics.write_text(
        json.dumps(
            {
                "accuracy": 0.5,
                "roc_auc": 0.6,
                "runtime_ms_per_sample": 0.2,
                "memory_peak_mb": 250.0,
                "n_samples": 2,
            }
        ),
        encoding="utf-8",
    )
    samples = tmp_path / "samples_test.jsonl"
    rows = [
        {
            "sentence_id": 1,
            "reference": "сьогодні гарна погода у місті",
            "correct": False,
            "pred_slot": 0,
        },
        {"sentence_id": 2, "reference": "київ є столицею україни", "correct": True, "pred_slot": 0},
    ]
    samples.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return metrics, samples


def _run(tmp_path: Path, scorer: object, **kwargs: object) -> dict[str, object]:
    test_path = tmp_path / "ua_asr.jsonl"
    test_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in _ROWS), encoding="utf-8"
    )
    kenlm_metrics, kenlm_samples = _kenlm_reports(tmp_path)
    kenlm_dir = tmp_path / "kenlm"
    kenlm_dir.mkdir()
    (kenlm_dir / "speech.klm").write_bytes(b"\0" * 2**20)
    return STAGE["run"](
        test_path,
        kenlm_metrics,
        kenlm_samples,
        tmp_path / "llm_evaluation_test.json",
        tmp_path / "llm_samples_test.jsonl",
        tmp_path / "llm_comparison_test.json",
        tmp_path / "plots",
        kenlm_dir=kenlm_dir,
        scorer=scorer,
        **kwargs,
    )


def test_llm_eval_measures_accuracy_speed_memory_and_compares(tmp_path: Path):
    scorer = FakeScorer()
    comparison = _run(tmp_path, scorer)

    metrics = json.loads((tmp_path / "llm_evaluation_test.json").read_text(encoding="utf-8"))
    assert metrics["accuracy"] == 1.0
    assert metrics["n_test"] == 2
    assert metrics["runtime_ms_per_sample"] > 0
    assert metrics["load_seconds"] >= 0
    assert metrics["memory_peak_mb"] is None or metrics["memory_peak_mb"] > 0
    assert metrics["memory_rss_mb"] is None or metrics["memory_rss_mb"] > 0
    assert metrics["memory_scoring_mb"] is None or metrics["memory_scoring_mb"] >= 0
    assert metrics["gpu_memory_mb"] is None
    assert set(metrics) == SCORE_MODEL_METRICS | {
        "model",
        "model_file",
        "load_seconds",
        "model_size_mb",
        "n_test",
    }
    assert metrics["accuracy_by_ngram"] == {"1": None, "2": None, "3": None}
    assert metrics["perplexity_by_ngram"] == {"1": None, "2": None, "3": None}
    # Each non-empty candidate is scored once; the empty one is never sent to the model.
    assert scorer.calls == 5

    samples = (tmp_path / "llm_samples_test.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(samples[0])
    assert first["pred_slot"] == 1
    assert first["perplexity_selected"] < first["perplexity_rejected"][0]
    assert set(first) == SCORE_MODEL_SAMPLE
    assert first["correct_by_ngram"] == {"1": None, "2": None, "3": None}

    assert comparison == json.loads(
        (tmp_path / "llm_comparison_test.json").read_text(encoding="utf-8")
    )
    assert comparison["kenlm"]["accuracy_on_llm_rows"] == 0.5
    assert comparison["accuracy_delta"] == pytest.approx(0.5)
    assert comparison["kenlm"]["model_size_mb"] == pytest.approx(1.0)
    assert comparison["slowdown"] == pytest.approx(metrics["runtime_ms_per_sample"] / 0.2)
    assert comparison["agreement"] == {
        "both_correct": 1,
        "kenlm_only": 0,
        "llm_only": 1,
        "neither": 0,
        "same_pick": 1,
    }
    assert (tmp_path / "plots" / "kenlm_vs_llm_test.png").read_bytes().startswith(b"\x89PNG")


def test_llm_eval_limit_compares_the_same_rows(tmp_path: Path):
    comparison = _run(tmp_path, FakeScorer(), limit=1)
    assert comparison["llm"]["n_samples"] == 1
    assert comparison["kenlm"]["accuracy_on_llm_rows"] == 0.0
    assert sum(comparison["agreement"][key] for key in ("both_correct", "llm_only")) == 1
