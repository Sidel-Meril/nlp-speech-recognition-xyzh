"""Evidence for each typical error: per-word KenLM scores, diff, corpus counts, candidates.

Writes one JSON file the explain-typical-errors skill reads before it writes explanations.
Every number in an explanation must come from this file.

    uv run --extra train python .claude/skills/explain-typical-errors/evidence.py \
        --errors reports/typical_errors_test.json --out .cache/typical_errors_evidence.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from speech_recognition_model.config import MODELING_TARGET, RANDOM_SEED  # noqa: E402
from speech_recognition_model.model import KenLMModel, load_model  # noqa: E402
from speech_recognition_model.utils import read_jsonl_table  # noqa: E402


def trial_model(trial_dir: Path, corpus_path: Path) -> tuple[KenLMModel, dict[str, object]]:
    """Retrain a stage 03 trial model exactly as ``03_tune.py`` does (tuning discards it).

    Same corpus, same domain-stratified ``train_test_split`` with ``RANDOM_SEED``, same order.
    """
    card = json.loads((trial_dir / "trial_card.json").read_text(encoding="utf-8"))
    order = int(card["train_params"]["ngram"])
    size = int(card["tuning"]["n_sentences_requested"])
    pool = read_jsonl_table(corpus_path)
    positions = np.arange(len(pool))
    corpus_pos = (
        positions
        if size == len(pool)
        else train_test_split(
            positions, train_size=size, stratify=pool["domain"], random_state=RANDOM_SEED
        )[0]
    )
    sentences = pool[MODELING_TARGET].astype("string").str.split().iloc[corpus_pos].tolist()
    if len(sentences) != int(card["train_params"]["n_sentences"]):
        raise RuntimeError(f"{trial_dir.name}: rebuilt {len(sentences)} sentences, card says "
                           f"{card['train_params']['n_sentences']}")
    info = {"path": f"retrained from {(trial_dir / 'trial_card.json').as_posix()}",
            "order": order, "n_sentences": len(sentences)}
    return KenLMModel.train(sentences, order), info


def raw_scores(model: object, sentence: str) -> list[tuple[float, int, bool]]:
    """(log10 P, matched n-gram length, OOV) for each word and for </s>."""
    raw = getattr(model, "model", model)
    words = sentence.split()
    if hasattr(raw, "full_scores"):
        scored = list(raw.full_scores(sentence, bos=True, eos=True))
    else:  # order-1 UnigramModel
        unknown = raw.logprob["<unk>"]
        scored = [(raw.logprob.get(word, unknown), 1, word not in raw.logprob) for word in words]
        scored.append((raw.logprob["</s>"], 1, False))
    return [(float(prob), int(length), bool(oov)) for prob, length, oov in scored]


def summarize(model: object, sentence: str) -> dict[str, object]:
    words = sentence.split()
    scored = raw_scores(model, sentence)
    n_words = len(words)
    total = sum(prob for prob, _, _ in scored)
    scores = [
        {"word": word, "log10_prob": round(prob, 4), "ngram_length": length, "oov": oov}
        for word, (prob, length, oov) in zip([*words, "</s>"], scored, strict=True)
    ]
    return {
        "text": sentence,
        "n_words": n_words,
        "total_log10_prob": round(total, 4),
        "mean_log10_prob_per_word": round(total / n_words, 4) if n_words else None,
        "perplexity": round(10 ** (-total / n_words), 1) if n_words else math.inf,
        "words": scores,
    }


def token_diff(reference: list[str], selected: list[str]) -> list[dict[str, object]]:
    matcher = difflib.SequenceMatcher(a=reference, b=selected, autojunk=False)
    return [
        {"op": op, "reference": reference[i1:i2], "selected": selected[j1:j2]}
        for op, i1, i2, j1, j2 in matcher.get_opcodes()
        if op != "equal"
    ]


def corpus_counts(corpus_path: Path, texts: list[str]) -> tuple[Counter, Counter, int]:
    """Unigram and bigram counts of the words and bigrams in ``texts``."""
    wanted_uni = {word for text in texts for word in text.split()}
    wanted_bi = {pair for text in texts for pair in zip(text.split(), text.split()[1:])}
    corpus = pd.read_json(corpus_path, lines=True)[MODELING_TARGET].astype(str)
    uni: Counter = Counter()
    bi: Counter = Counter()
    for sentence in corpus:
        tokens = sentence.split()
        uni.update(token for token in tokens if token in wanted_uni)
        bi.update(pair for pair in zip(tokens, tokens[1:]) if pair in wanted_bi)
    return uni, bi, len(corpus)


def candidates_for(test_table: pd.DataFrame, sentence_id: int, model: object) -> list[dict]:
    row = test_table.loc[test_table["sentence_id"] == sentence_id]
    if row.empty:
        return []
    row = row.iloc[0]
    columns = sorted(
        (c for c in test_table.columns if re.fullmatch(r"candidate_\d+", c)),
        key=lambda c: int(c.split("_")[1]),
    )
    out = []
    for column in columns:
        text = str(row[column])
        summary = summarize(model, text)
        out.append({
            "slot": int(column.split("_")[1]),
            "is_reference": int(column.split("_")[1]) == int(row["gold_slot"]),
            "text": text,
            "n_words": summary["n_words"],
            "total_log10_prob": summary["total_log10_prob"],
            "perplexity": summary["perplexity"],
        })
    out.sort(key=lambda item: (item["perplexity"], item["slot"]))
    for rank, item in enumerate(out, start=1):
        item["rank_by_perplexity"] = rank
    return out


def word_bonus_interval(candidates: list[dict]) -> dict[str, object] | None:
    """Range of beta where total_log10_prob + beta * n_words ranks the reference first.

    beta = 0 is plain total probability; per-word perplexity is not of this form. A
    candidate with the same word count and the same total (an OOV misspelling scores exactly
    like the OOV reference word) cannot be separated by any beta: it is listed in ``ties``
    and decided by slot order. ``beating_same_length`` lists same-length candidates that are
    strictly more probable; any of them makes the interval infeasible. Returns None when no
    candidate is marked as the reference.
    """
    refs = [c for c in candidates if c["is_reference"]]
    if not refs:
        return None
    ref = refs[0]
    low, high = -math.inf, math.inf
    ties, beating = [], []
    for other in candidates:
        if other["is_reference"] or other["text"] == ref["text"]:
            continue
        d_total = ref["total_log10_prob"] - other["total_log10_prob"]
        d_words = ref["n_words"] - other["n_words"]
        if d_words == 0:
            if abs(d_total) < 1e-6:
                ties.append(other["text"])
            elif d_total < 0:
                beating.append(other["text"])
        elif d_words > 0:
            low = max(low, -d_total / d_words)
        else:
            high = min(high, -d_total / d_words)
    feasible = low < high and not beating
    return {
        "beta_min": None if low == -math.inf else round(low, 4),
        "beta_max": None if high == math.inf else round(high, 4),
        "feasible": feasible,
        "beta_0_picks_reference": feasible and low < 0 < high,
        "ties": ties,
        "beating_same_length": beating,
    }


def run(
    errors_path: Path,
    model_path: Path,
    test_path: Path,
    corpus_path: Path,
    out: Path,
    trial_dir: Path | None = None,
) -> None:
    errors = json.loads(errors_path.read_text(encoding="utf-8"))
    errors = errors["errors"] if isinstance(errors, dict) else errors
    if trial_dir is not None:
        model, model_info = trial_model(trial_dir, corpus_path)
    else:
        model = load_model(model_path)["model"]
        model_info = {"path": model_path.as_posix(), "order": getattr(model, "order", None)}
    try:
        _write_evidence(errors, errors_path, model, model_info, test_path, corpus_path, out)
    finally:
        if trial_dir is not None:
            model.discard()


def _write_evidence(
    errors: list[dict],
    errors_path: Path,
    model: object,
    model_info: dict[str, object],
    test_path: Path,
    corpus_path: Path,
    out: Path,
) -> None:
    test_table = pd.read_json(test_path, lines=True) if test_path.is_file() else pd.DataFrame()
    texts = [text for error in errors for text in (error["reference"], error["selected"])]
    uni, bi, n_corpus = corpus_counts(corpus_path, texts)

    records = []
    for error in errors:
        ref, sel = summarize(model, error["reference"]), summarize(model, error["selected"])
        for side in (ref, sel):
            for item in side["words"]:
                item["corpus_count"] = None if item["word"] == "</s>" else uni[item["word"]]
        diff = token_diff(error["reference"].split(), error["selected"].split())
        changed = sorted({w for op in diff for w in (*op["reference"], *op["selected"])})
        bigrams = {
            side: [
                {"bigram": f"{a} {b}", "count": bi[(a, b)]}
                for a, b in zip(text.split(), text.split()[1:])
                if a in changed or b in changed
            ]
            for side, text in (("reference", error["reference"]), ("selected", error["selected"]))
        }
        total_prefers = (
            "reference" if ref["total_log10_prob"] > sel["total_log10_prob"] else "selected"
        )
        candidates = (
            candidates_for(test_table, error["sentence_id"], model)
            if not test_table.empty else []
        )
        records.append({
            "sentence_id": error["sentence_id"],
            "error_type": error.get("error_type"),
            "reported_perplexity": {
                "reference": error.get("perplexity_reference"),
                "selected": error.get("perplexity_selected"),
            },
            "diff": diff,
            "reference": ref,
            "selected": sel,
            "decision": {
                "rule": "lowest perplexity = 10 ** (-total_log10_prob / n_words)",
                "total_log10_prob_prefers": total_prefers,
                "perplexity_prefers": "selected",
                "length_normalization_flip": total_prefers == "reference",
                "word_count_difference": sel["n_words"] - ref["n_words"],
                "word_bonus_interval": word_bonus_interval(candidates),
            },
            "changed_word_corpus_counts": {word: uni[word] for word in changed},
            "changed_bigram_corpus_counts": bigrams,
            "candidates": candidates,
        })

    intervals = [r["decision"]["word_bonus_interval"] for r in records]
    lows = [i["beta_min"] for i in intervals if i and i["feasible"] and i["beta_min"] is not None]
    highs = [i["beta_max"] for i in intervals if i and i["feasible"] and i["beta_max"] is not None]
    common = {
        "beta_min": max(lows) if lows else None,
        "beta_max": min(highs) if highs else None,
        "n_errors_feasible": sum(bool(i and i["feasible"]) for i in intervals),
        "n_errors_with_ties": sum(bool(i and i["ties"]) for i in intervals),
    }
    common["one_beta_fixes_all_feasible"] = (
        common["beta_min"] is None or common["beta_max"] is None
        or common["beta_min"] < common["beta_max"]
    )
    deviations = [
        abs(r[side]["perplexity"] - r["reported_perplexity"][side]) / r["reported_perplexity"][side]
        for r in records
        for side in ("reference", "selected")
        if r["reported_perplexity"][side]
    ]
    check = {"max_relative_deviation": max(deviations, default=0.0)}
    check["matches_reported"] = check["max_relative_deviation"] < 1e-3
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "errors_file": errors_path.as_posix(),
                "model": model_info,
                "perplexity_check": check,
                "corpus": {
                    "path": corpus_path.as_posix(),
                    "n_sentences": n_corpus,
                    "note": "stage 02 corpus; the model was trained on a sample of it, so a "
                    "word with count > 0 can still be OOV for the model (see words[].oov)",
                },
                "word_bonus_common_interval": common,
                "errors": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"{len(records)} errors -> {out}; perplexity check {check}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--errors", type=Path, default=None,
                        help="default: reports/typical_errors_test.json, or the trial's file")
    parser.add_argument("--model", type=Path, default=Path("models/speech_kenlm.joblib"))
    parser.add_argument("--trial", type=Path, default=None,
                        help="reports/experiments/<trial>: retrain that stage 03 trial's model")
    parser.add_argument("--test-table", type=Path, default=Path("data/ua_asr_test.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/sentences.jsonl"))
    parser.add_argument("--out", type=Path, default=None,
                        help="default: .cache/typical_errors_evidence[_<trial>].json")
    args = parser.parse_args()
    errors = args.errors or (
        args.trial / "typical_errors_test.json" if args.trial
        else Path("reports/typical_errors_test.json")
    )
    suffix = f"_{args.trial.name}" if args.trial else ""
    out = args.out or Path(f".cache/typical_errors_evidence{suffix}.json")
    run(errors, args.model, args.test_table, args.corpus, out, args.trial)


if __name__ == "__main__":
    main()
