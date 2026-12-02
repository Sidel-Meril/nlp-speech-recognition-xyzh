"""Stage 05: score the held-out ASR n-best list.

``score_model`` scores every utterance and returns aggregated metrics and
per-sample rows. Accuracy is exact string match against the reference. ROC AUC
asks whether the reference outranks the other candidates. Accuracy and
reference perplexity are also reported at n-gram orders 1-3 (history truncated
to n - 1 words). The model's order, corpus size, and train metrics live in
``reports/training_card.json`` from stage 04.

Outputs: aggregated metrics (with the five most confident misses under
``typical_errors@5``, as in the training card), the 12 most confident misses, one JSON line per
utterance, and five charts from ``plots.py`` (accuracy and perplexity by
n-gram order, accuracy vs. dataset size, selected/rejected perplexity
distributions, and error categories). ``--tuning`` adds every stage 03 trial to
the accuracy vs. dataset size chart.

Usage::

    python src/speech_recognition_model/05_eval.py \
        --test data/ua_asr_hypotheses_500.jsonl --model models/speech_kenlm.joblib \
        --tuning reports/best_params.json \
        --test-metrics reports/evaluation_test.json \
        --errors-test reports/typical_errors_test.json \
        --samples-test reports/samples_test.jsonl --plots reports/plots
"""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Sequence
from pathlib import Path

import joblib

from speech_recognition_model.metrics import score_model, typical_errors
from speech_recognition_model.plots import save_plots
from speech_recognition_model.utils import load_ua_asr_hypotheses

# The training card's typical-errors key and size, so both reports use the same block.
_train = importlib.import_module("speech_recognition_model.04_train")


def _write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


def tuning_points(best_params_path: Path) -> list[dict[str, object]]:
    """Test accuracy of every stage 03 trial, for the dataset-size chart."""
    payload = json.loads(best_params_path.read_text(encoding="utf-8"))
    return [
        {
            "ngram": int(trial["ngram"]),
            "n_sentences": int(trial["n_sentences"]),
            "accuracy": float(trial["test_accuracy"]),
        }
        for trial in payload.get("trials", [])
    ]


def run(
    test_path: Path,
    model_path: Path,
    test_metrics_path: Path,
    *,
    errors_test_path: Path,
    samples_test_path: Path,
    plots_dir: Path,
    size_points: Sequence[dict[str, object]] = (),
) -> dict[str, object]:
    frame = load_ua_asr_hypotheses(test_path)
    bundle = joblib.load(model_path)
    chosen = bundle["chosen"]
    n_sentences = chosen.get("n_sentences", bundle["experiments"][0]["n_sentences"])
    payload = write_report(
        score_model(bundle["model"], frame),
        n_train=int(bundle.get("n_train", 0)),
        n_test=len(frame),
        ngram=int(chosen["order"]),
        n_sentences=int(n_sentences),
        test_metrics_path=test_metrics_path,
        errors_test_path=errors_test_path,
        samples_test_path=samples_test_path,
        plots_dir=plots_dir,
        size_points=size_points,
    )
    print(
        f"test accuracy={payload['accuracy']:.3f} "
        f"roc_auc={payload['roc_auc']} -> {test_metrics_path}; plots -> {plots_dir}"
    )
    return payload


def write_report(
    scored: dict[str, object],
    *,
    n_train: int,
    n_test: int,
    ngram: int,
    n_sentences: int,
    test_metrics_path: Path,
    errors_test_path: Path,
    samples_test_path: Path,
    plots_dir: Path,
    size_points: Sequence[dict[str, object]] = (),
) -> dict[str, object]:
    """Write metrics, typical errors, samples and plots for one scored test split.

    Stage 03 calls this per trial with a model it has just trained.
    """
    metrics = scored["metrics"]
    samples = scored["samples"]
    errors = typical_errors(samples)
    payload = {
        **metrics,
        "n_train": int(n_train),
        "n_test": int(n_test),
        _train.CARD_ERRORS_KEY: {"test": errors[: _train.CARD_ERRORS]},
    }
    _write(test_metrics_path, payload)
    _write(errors_test_path, {"errors": errors})
    _write_jsonl(samples_test_path, samples)
    current = {
        "ngram": int(ngram),
        "n_sentences": int(n_sentences),
        "accuracy": float(metrics["accuracy"]),
    }
    save_plots(metrics, samples, plots_dir, size_points=size_points, current=current)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="05_eval", description=__doc__)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tuning", type=Path, default=None)
    parser.add_argument("--test-metrics", type=Path, required=True)
    parser.add_argument("--errors-test", type=Path, required=True)
    parser.add_argument("--samples-test", type=Path, required=True)
    parser.add_argument("--plots", type=Path, required=True)
    args = parser.parse_args(argv)
    run(
        args.test,
        args.model,
        args.test_metrics,
        errors_test_path=args.errors_test,
        samples_test_path=args.samples_test,
        plots_dir=args.plots,
        size_points=tuning_points(args.tuning) if args.tuning else (),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
