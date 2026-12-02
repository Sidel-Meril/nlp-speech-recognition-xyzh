"""Stage 04: train one KenLM n-gram order on the UberText training corpus.

The whole engineered UberText table is the training set. ``--params`` reads
``reports/best_params.json`` from stage 03 and trains the tuned ``ngram`` on a
domain-stratified sample of exactly the tuned ``n_sentences`` (the same
sklearn split stage 03 used for that trial). Without ``--params``,
``--ngram`` and ``--corpus-fraction`` choose the order and the sample. The
KenLM file goes to ``--kenlm-dir`` (default: beside the bundle). Validation is
a separate ASR n-best file scored in stage 05.

Training reads only stage 02 outputs: the preprocessed corpus (``--data``) and the
fitted sklearn preprocessor (``--preprocessor``), never the raw UberText JSONL. The
joblib bundle stores the preprocessor next to the KenLM model, so a later step can
score raw Ukrainian rows (``line_id``, ``text``, ``domain``)::

    bundle = joblib.load("models/speech_kenlm.joblib")
    table = bundle["preprocessor"].transform(raw)
    score_model(bundle["model"], table)

The training card's download counts come from ``corpus_metadata.json`` (stage 01).

Usage::

    python src/speech_recognition_model/04_train.py \
        --data data/sentences.jsonl \
        --corpus-metadata data/corpus_metadata.json \
        --model models/speech_kenlm.joblib --kenlm-dir models/kenlm \
        --preprocessor models/speech_preprocessor.joblib \
        --params reports/best_params.json \
        --training-card reports/training_card.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from speech_recognition_model.config import (
    CORPUS_FRACTION,
    MODELING_FEATURES,
    MODELING_TARGET,
    NGRAM,
    RANDOM_SEED,
)
from speech_recognition_model.metrics import score_model, typical_errors
from speech_recognition_model.model import KenLMModel, stored_path
from speech_recognition_model.utils import read_jsonl_table

# Most confident misses per split copied into the training card.
CARD_ERRORS = 5
CARD_ERRORS_KEY = f"typical_errors@{CARD_ERRORS}"


def run(
    data_path: Path,
    model_path: Path,
    *,
    card_path: Path,
    corpus_metadata_path: Path,
    preprocessor_path: Path,
    ngram: int = NGRAM,
    corpus_fraction: float = CORPUS_FRACTION,
    params_path: Path | None = None,
    kenlm_dir: Path | None = None,
    n_test: int = 0,
) -> Path:
    train = read_jsonl_table(data_path)
    n_sentences = round(len(train) * min(float(corpus_fraction), 1.0))
    if params_path is not None:
        tuned = json.loads(params_path.read_text(encoding="utf-8"))["params"]
        ngram = int(tuned["ngram"])
        n_sentences = min(len(train), int(tuned["n_sentences"]))
        print(f"best params from {params_path}: {tuned}")
    positions = np.arange(len(train))
    corpus_pos = (
        positions
        if n_sentences == len(train)
        else train_test_split(
            positions,
            train_size=n_sentences,
            stratify=train["domain"],
            random_state=RANDOM_SEED,
        )[0]
    )
    fraction = n_sentences / len(train)
    fit(
        train,
        corpus_pos,
        model_path,
        card_path=card_path,
        corpus_metadata_path=corpus_metadata_path,
        preprocessor_path=preprocessor_path,
        order=int(ngram),
        fraction=fraction,
        kenlm_dir=kenlm_dir,
        n_test=n_test,
    )
    return model_path


def fit(
    train: pd.DataFrame,
    corpus_pos: np.ndarray,
    model_path: Path,
    *,
    card_path: Path,
    corpus_metadata_path: Path,
    preprocessor_path: Path,
    order: int,
    fraction: float,
    kenlm_dir: Path | None = None,
    n_test: int = 0,
) -> dict[str, object]:
    """Train on ``train.iloc[corpus_pos]``; write the bundle and the card.

    Stage 03 calls this once per tuning trial with its own corpus positions.
    """
    matrix = train.loc[:, MODELING_FEATURES]
    preprocessor = joblib.load(preprocessor_path)
    train_corpus = train.iloc[corpus_pos].reset_index(drop=True)

    sentences = train_corpus[MODELING_TARGET].astype("string").str.split().tolist()
    stem = f"kenlm_o{order}_f{int(round(fraction * 100))}"
    dest = (kenlm_dir or model_path.parent) / f"{stem}{KenLMModel.suffix(order)}"
    model = KenLMModel.train(sentences, order)
    model.save(dest)
    # Stage 02 already wrote the n-best columns (candidate_*, gold_slot).
    scored = score_model(model, train)
    experiment = {
        "order": order,
        "fraction": fraction,
        "kenlm": stored_path(dest),
        "n_sentences": int(len(sentences)),
        "n_tokens": int(sum(len(tokens) for tokens in sentences)),
        "trainer": KenLMModel.trainer,
    }
    print(
        f"order={order} fraction={fraction:.0%} "
        f"sentences={len(sentences)} accuracy={scored['metrics']['accuracy']:.3f}"
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "preprocessor": preprocessor,
            "columns": list(matrix.columns),
            "n_train": int(len(train)),
            "n_test": int(n_test),
            "chosen": {
                "order": experiment["order"],
                "fraction": experiment["fraction"],
                "n_sentences": experiment["n_sentences"],
                "trainer": experiment["trainer"],
            },
            "experiments": [experiment],
        },
        model_path,
    )
    _write_card(
        train,
        corpus_metadata_path,
        card_path,
        experiment,
        metrics=scored["metrics"],
        errors=typical_errors(scored["samples"], CARD_ERRORS),
        n_train=len(train),
        n_test=n_test,
    )
    print(f"trained -> {model_path}")
    return experiment


def _write_card(
    frame: pd.DataFrame,
    corpus_metadata_path: Path,
    card_path: Path,
    experiment: dict[str, object],
    *,
    metrics: dict[str, object],
    errors: list[dict[str, object]],
    n_train: int,
    n_test: int,
) -> None:
    from speech_recognition_model.config import MAX_TOKENS, MIN_TOKENS, N_CANDIDATES

    metadata = json.loads(corpus_metadata_path.read_text(encoding="utf-8"))
    downloaded = metadata.get("sample_target_by_domain", {})
    card = {
        **metadata,
        "downloaded_sentences": int(sum(downloaded.values())),
        "downloaded_by_domain": {str(name): int(count) for name, count in downloaded.items()},
        "sentences_after_preprocess": int(len(frame)),
        "tokens_after_preprocess": int(frame["token_count"].sum()),
        "modeled_by_domain": {
            str(name): int(count)
            for name, count in frame["domain"].astype("string").value_counts().items()
        },
        "dataset_features": {
            "min_tokens": MIN_TOKENS,
            "max_tokens": MAX_TOKENS,
        },
        "train_params": {
            "ngram": int(experiment["order"]),
            "corpus_fraction": float(experiment["fraction"]),
        },
        "eval": {
            "n_candidates": N_CANDIDATES,
        },
        "n_train": int(n_train),
        "n_test": int(n_test),
        "kenlm": experiment["kenlm"],
        "n_sentences": int(experiment["n_sentences"]),
        "n_tokens": int(experiment["n_tokens"]),
        "trainer": experiment["trainer"],
        "metrics": {"train": metrics},
        CARD_ERRORS_KEY: {"train": errors},
    }
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"training card -> {card_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="04_train", description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--corpus-metadata", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--preprocessor", type=Path, required=True)
    parser.add_argument("--ngram", type=int, default=NGRAM)
    parser.add_argument("--corpus-fraction", type=float, default=CORPUS_FRACTION)
    parser.add_argument("--params", type=Path, default=None)
    parser.add_argument("--kenlm-dir", type=Path, default=None)
    parser.add_argument("--n-test", type=int, default=0)
    parser.add_argument("--training-card", type=Path, required=True)
    args = parser.parse_args(argv)
    run(
        args.data,
        args.model,
        card_path=args.training_card,
        corpus_metadata_path=args.corpus_metadata,
        preprocessor_path=args.preprocessor,
        ngram=args.ngram,
        corpus_fraction=args.corpus_fraction,
        params_path=args.params,
        kenlm_dir=args.kenlm_dir,
        n_test=args.n_test,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
