"""Stage 02: normalize UberText sentences and build the synthetic n-best table.

The pipeline is Ukrainian-only: NLTK Punkt sentence segmentation (Russian model plus
Ukrainian abbreviations) and NLTK ``word_tokenize``. The data contract runs on
normalized sentences and drops the rows that fail it.

``--test`` / ``--test-out`` also write the held-out ASR n-best file normalized
once (``transform_text``) so stage 03 scores every trial on it
without re-normalizing. Stage 05 still reads the original ASR JSONL.

The sklearn pipeline is dumped to ``models/speech_preprocessor.joblib`` and embedded
in the train checkpoint. Its steps come from ``transformations.py``.

Usage::

    python src/speech_recognition_model/02_engineer.py \
        --raw data/raw_ubertext.jsonl --out data/sentences.jsonl \
        --preprocessor models/speech_preprocessor.joblib \
        --test data/ua_asr_hypotheses_500.jsonl --test-out data/ua_asr_test.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from speech_recognition_model.config import (
    DATA_CONTRACT_PATH,
)
from speech_recognition_model.transformations import (
    build_features,
    clean_text,
    expand_abbreviations,
    lowercase,
    normalize_punctuation,
    normalize_unicode,
    prepare_raw,
    segment_sentences,
    spell_numbers,
    to_plain_text,
    tokenize,
    validate,
)
from speech_recognition_model.utils import (
    load_ua_asr_hypotheses,
    read_jsonl_table,
    write_jsonl_table,
)


def build_pipeline(
    data_contract_path: Path = DATA_CONTRACT_PATH,
) -> Pipeline:
    """Raw UberText frame -> modeling table.

    prepare, then text normalization (regex clean, unicode, punctuation,
    NLTK sentence segmentation, abbreviation expansion, numbers to words (num2words),
    NLTK word tokenization, lowercase),
    the data contract
    (drops invalid sentences), plain text, then features. Segmentation and
    tokenization run on cased text.
    """
    steps = [
        ("prepare", prepare_raw, None),
        ("clean_text", clean_text, None),
        ("unicode", normalize_unicode, None),
        ("punctuation", normalize_punctuation, None),
        ("segment", segment_sentences, None),
        ("abbreviations", expand_abbreviations, None),
        ("numbers", spell_numbers, None),
        ("tokenize", tokenize, None),
        ("lowercase", lowercase, None),
        ("data_contract", validate, {"contract_path": data_contract_path}),
        ("plain_text", to_plain_text, None),
        ("features", build_features, None),
    ]
    return Pipeline(
        [(name, FunctionTransformer(func, kw_args=kwargs)) for name, func, kwargs in steps]
    )


def run(
    raw_path: Path,
    out_path: Path,
    preprocessor_path: Path,
    test_path: Path | None = None,
    test_out_path: Path | None = None,
) -> pd.DataFrame:
    """Fit the pipeline on raw UberText, write the modeling table, dump the pipeline.

    With ``test_path`` and ``test_out_path``, also write the normalized ASR n-best table.
    """
    if (test_path is None) != (test_out_path is None):
        raise ValueError("pass both test_path and test_out_path, or neither")
    pipeline = build_pipeline()
    checked = pipeline.fit_transform(read_jsonl_table(raw_path))

    write_jsonl_table(checked, out_path)
    preprocessor_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, preprocessor_path)
    print(f"engineered {len(checked)} rows -> {out_path}")
    print(f"preprocessor -> {preprocessor_path}")
    if test_path is not None and test_out_path is not None:
        asr = load_ua_asr_hypotheses(test_path)
        write_jsonl_table(asr, test_out_path)
        print(f"normalized {len(asr)} ASR utterances -> {test_out_path}")
    return checked


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="02_engineer", description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preprocessor", type=Path, required=True)
    parser.add_argument("--test", type=Path, help="original ASR n-best JSONL")
    parser.add_argument("--test-out", type=Path, help="normalized ASR table for stage 03")
    args = parser.parse_args(argv)
    run(
        args.raw,
        args.out,
        args.preprocessor,
        test_path=args.test,
        test_out_path=args.test_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
