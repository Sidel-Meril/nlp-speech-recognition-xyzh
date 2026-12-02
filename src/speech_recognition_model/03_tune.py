"""Stage 03: Optuna grid over KenLM n-gram order and training-corpus size.

The grid is every n-gram order in ``TUNE_NGRAMS`` crossed with every sentence
count in ``TUNE_SIZES``. Both inputs are stage 02 outputs, read once:
``--data`` (engineered sentences) and ``--test-table`` (the ASR n-best file,
already normalized). Each trial draws exactly ``n_sentences`` sentences with
a sklearn ``train_test_split`` stratified by domain (the same split stage 04
uses for the tuned size), trains KenLM on them, and scores only the ASR table. The
study maximizes accuracy on it, so the best trial is the best model on the ASR
hypotheses.

A trial is not a full stage 04 run: it does not score the training table, save
a model bundle or KenLM file, or read the raw corpus. Stage 04 trains the best
parameters once.

Every trial keeps its own experiment folder. ``<experiments>/<trial>/`` holds
``trial_card.json`` (order, sample size, token count, test metrics and
``typical_errors@5``) plus the stage 05 ``evaluation_test.json``,
``typical_errors_test.json``, ``samples_test.jsonl``, and the five ``plots.py``
charts under ``plots/``. Its accuracy vs. dataset size chart includes every
trial completed before it.

Trials are stored in a local SQLite database and resumed when that file
already holds the study. Once every grid point has a completed trial, no new
trials run. Tuning plots are written once the study is finished.

Usage::

    python src/speech_recognition_model/03_tune.py \
        --data data/sentences.jsonl --test-table data/ua_asr_test.jsonl \
        --out reports/best_params.json --storage reports/speech_kenlm.db \
        --experiments reports/experiments \
        --history reports/plots/optimization_history.html \
        --importances reports/plots/param_importances.html \
        --parallel reports/plots/parallel_coordinate.html \
        --slice reports/plots/parameter_slice.html
"""

from __future__ import annotations

import argparse
import importlib
import json
import warnings
from pathlib import Path

import numpy as np
import optuna
from optuna.exceptions import ExperimentalWarning
from optuna.samplers import GridSampler
from optuna.trial import TrialState
from optuna.visualization import (
    plot_optimization_history,
    plot_parallel_coordinate,
    plot_param_importances,
    plot_slice,
)
from sklearn.model_selection import train_test_split

from speech_recognition_model.config import (
    MODELING_TARGET,
    RANDOM_SEED,
    TUNE_NGRAMS,
    TUNE_SIZES,
)
from speech_recognition_model.metrics import score_model
from speech_recognition_model.model import KenLMModel
from speech_recognition_model.utils import read_jsonl_table

_train = importlib.import_module("speech_recognition_model.04_train")
_eval = importlib.import_module("speech_recognition_model.05_eval")

STUDY_NAME = "speech_kenlm"


def _sqlite_url(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + path.resolve().as_posix()


def _save_tuning_plots(
    study: optuna.Study,
    history_path: Path,
    importances_path: Path,
    parallel_path: Path,
    slice_path: Path,
) -> None:
    plots = (
        (plot_optimization_history, history_path),
        (plot_param_importances, importances_path),
        (plot_parallel_coordinate, parallel_path),
        (plot_slice, slice_path),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for plot, path in plots:
            path.parent.mkdir(parents=True, exist_ok=True)
            plot(study).write_html(path)


def _size_points(study: optuna.Study) -> list[dict[str, object]]:
    """Test accuracy of the trials completed so far, for the dataset-size chart."""
    return [
        {
            "ngram": int(trial.user_attrs["ngram"]),
            "n_sentences": int(trial.user_attrs["n_sentences"]),
            "accuracy": float(trial.user_attrs["test_accuracy"]),
        }
        for trial in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    ]


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run(
    data_path: Path,
    out_path: Path,
    *,
    test_table_path: Path,
    storage_path: Path,
    experiments_dir: Path,
    history_path: Path,
    importances_path: Path,
    parallel_path: Path,
    slice_path: Path,
    ngrams: tuple[int, ...] = TUNE_NGRAMS,
    sizes: tuple[int, ...] = TUNE_SIZES,
) -> dict[str, object]:
    if not ngrams or not sizes:
        raise ValueError("the grid needs at least one n-gram order and one size")
    pool = read_jsonl_table(data_path)
    too_big = sorted(size for size in sizes if size > len(pool))
    if too_big:
        raise ValueError(
            f"sizes {too_big} exceed the {len(pool)} training sentences; "
            "raise --fraction in stage 01"
        )
    test = read_jsonl_table(test_table_path)
    n_test = int(len(test))
    tokens = pool[MODELING_TARGET].astype("string").str.split()
    positions = np.arange(len(pool))

    def objective(trial: optuna.Trial) -> float:
        order = int(trial.suggest_categorical("ngram", list(ngrams)))
        size = int(trial.suggest_categorical("n_sentences", list(sizes)))
        name = f"trial_{trial.number:03d}_o{order}_n{size}"
        report_dir = experiments_dir / name
        errors_path = report_dir / "typical_errors_test.json"
        corpus_pos = (
            positions
            if size == len(pool)
            else train_test_split(
                positions, train_size=size, stratify=pool["domain"], random_state=RANDOM_SEED
            )[0]
        )
        sentences = tokens.iloc[corpus_pos].tolist()
        model = KenLMModel.train(sentences, order)
        try:
            scored = score_model(model, test)
        finally:
            model.discard()
        metrics = _eval.write_report(
            scored,
            n_train=len(sentences),
            n_test=n_test,
            ngram=order,
            n_sentences=len(sentences),
            test_metrics_path=report_dir / "evaluation_test.json",
            errors_test_path=errors_path,
            samples_test_path=report_dir / "samples_test.jsonl",
            plots_dir=report_dir / "plots",
            size_points=_size_points(trial.study),
        )
        summary = {
            "trial": trial.number,
            "experiment": name,
            "ngram": order,
            "n_sentences_requested": size,
            "n_sentences": len(sentences),
            "test_accuracy": float(metrics["accuracy"]),
            "test_roc_auc": metrics["roc_auc"],
            "test_candidate_perplexity": metrics["candidate_perplexity"],
        }
        card = {
            "tuning": {"trial": trial.number, "experiment": name, "n_sentences_requested": size},
            "train_params": {"ngram": order, "n_sentences": len(sentences)},
            "n_tokens": int(sum(len(sentence) for sentence in sentences)),
            "n_test": n_test,
            "trainer": KenLMModel.trainer,
            "metrics": {
                "test": {
                    key: value
                    for key, value in metrics.items()
                    if key not in ("n_train", "n_test", _train.CARD_ERRORS_KEY)
                }
            },
            _train.CARD_ERRORS_KEY: metrics[_train.CARD_ERRORS_KEY],
        }
        _write_json(report_dir / "trial_card.json", card)
        for key, value in summary.items():
            trial.set_user_attr(key, value)
        print(f"{name}: test accuracy={metrics['accuracy']:.3f}")
        return float(metrics["accuracy"])

    search_space = {"ngram": list(ngrams), "n_sentences": list(sizes)}
    setup = {"search_space": search_space, "objective": "test_accuracy"}
    study = optuna.create_study(
        direction="maximize",
        sampler=GridSampler(search_space, seed=RANDOM_SEED),
        study_name=STUDY_NAME,
        storage=_sqlite_url(storage_path),
        load_if_exists=True,
    )
    stored = study.user_attrs.get("setup")
    if stored is None:
        study.set_user_attr("setup", setup)
    elif stored != setup:
        raise ValueError(
            f"{storage_path} holds a study for {stored}, not {setup}; delete it to start over"
        )
    n_trials = len(ngrams) * len(sizes)
    completed = [trial for trial in study.trials if trial.state == TrialState.COMPLETE]
    remaining = n_trials - len(completed)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, n_jobs=1)
    completed = [trial for trial in study.trials if trial.state == TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("optuna finished without a completed trial")
    best = study.best_trial
    _save_tuning_plots(study, history_path, importances_path, parallel_path, slice_path)
    payload: dict[str, object] = {
        "params": {
            "ngram": int(best.params["ngram"]),
            "n_sentences": int(best.params["n_sentences"]),
        },
        "test_accuracy": float(best.value),
        "experiment": str(best.user_attrs["experiment"]),
        "n_trials": n_trials,
        "n_test": n_test,
        "trials": sorted(
            (dict(trial.user_attrs) for trial in completed),
            key=lambda item: int(item["trial"]),
        ),
    }
    _write_json(out_path, payload)
    print(
        f"tuned ngram={payload['params']['ngram']} "
        f"n_sentences={payload['params']['n_sentences']} "
        f"test_accuracy={payload['test_accuracy']:.3f} -> {out_path}; "
        f"trials -> {storage_path}; experiments -> {experiments_dir}"
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="03_tune", description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--test-table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--storage", type=Path, required=True)
    parser.add_argument("--experiments", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--importances", type=Path, required=True)
    parser.add_argument("--parallel", type=Path, required=True)
    parser.add_argument("--slice", type=Path, required=True)
    parser.add_argument("--ngrams", type=int, nargs="+", default=list(TUNE_NGRAMS))
    parser.add_argument("--sizes", type=int, nargs="+", default=list(TUNE_SIZES))
    args = parser.parse_args(argv)
    run(
        args.data,
        args.out,
        test_table_path=args.test_table,
        storage_path=args.storage,
        experiments_dir=args.experiments,
        history_path=args.history,
        importances_path=args.importances,
        parallel_path=args.parallel,
        slice_path=args.slice,
        ngrams=tuple(args.ngrams),
        sizes=tuple(args.sizes),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
