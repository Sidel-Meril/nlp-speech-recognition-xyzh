"""JSONL table IO and held-out ASR n-best loading."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from speech_recognition_model.transformations import transform_text


def read_jsonl_table(path: Path) -> pd.DataFrame:
    """Read a one-record-per-line JSONL table without dtype inference.

    JSON numbers stay numbers and JSON strings stay strings, so a digit-only
    sentence is never turned into an integer.
    """
    return pd.read_json(path, lines=True, dtype=False)


def write_jsonl_table(frame: pd.DataFrame, path: Path) -> None:
    """Write a table as UTF-8 JSONL, one record per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = frame.to_json(orient="records", lines=True, force_ascii=False)
    if text and not text.endswith("\n"):
        text += "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def load_ua_asr_hypotheses(path: Path) -> pd.DataFrame:
    """Load the held-out ASR n-best JSONL into a rescoring table.

    Each line has ``utt_id``, ``reference``, and ``hypotheses``. Text is
    normalized with the same ``transform_text`` rules as UberText. Rows whose
    reference fails the token-length filter are dropped.
    """
    rows: list[dict[str, object]] = []
    sentence_id = 1
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        reference = transform_text(record["reference"])
        if reference is None:
            continue
        raw_hyps = list(record["hypotheses"])
        if not raw_hyps:
            raise ValueError(f"empty hypotheses for {record.get('utt_id')}")
        candidates: list[str] = []
        for hyp in raw_hyps:
            cleaned = transform_text(hyp)
            candidates.append(cleaned if cleaned is not None else "")
        gold = next(
            (index for index, text in enumerate(candidates) if text == reference),
            0,
        )
        row: dict[str, object] = {
            "sentence_id": sentence_id,
            "utt_id": str(record["utt_id"]),
            "reference": reference,
            "domain": "ua_asr",
            "token_count": len(reference.split()),
            "gold_slot": gold,
        }
        for index, text in enumerate(candidates):
            row[f"candidate_{index}"] = text
        rows.append(row)
        sentence_id += 1
    if not rows:
        raise RuntimeError(f"no usable ASR hypotheses in {path}")
    return pd.DataFrame(rows)
