"""Stage 01: load the UberText 2.0 training corpus.

Rows come from the sentenced text_only exports on https://lang.org.ua/en/ubertext/.
This stage is training-only; validation lives in ``data/ua_asr_hypotheses_500.jsonl``.

``--fraction`` is stratified by domain: each domain keeps
``round(fraction * ESTIMATED_SENTENCES[domain])`` sentences, so the sample keeps the
corpus domain mix. A fraction of 1 streams every line.

Usage::

    python src/speech_recognition_model/01_get_data.py \
        --out data/raw_ubertext.jsonl --metadata data/corpus_metadata.json \
        --fraction 0.001
"""

from __future__ import annotations

import argparse
import bz2
import gc
import json
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

import numpy as np

from speech_recognition_model.config import RANDOM_SEED

# First-N window each sentenced export is reservoir-sampled down to this cap.
# Zero reads the whole file. The news export is about 3.4 GB compressed.
SCAN_FACTOR = 30
_WRITE_CHUNK = 50_000

# UberText 2.0 preprint (Chaplynskyi, 2023), Table 1: tokens per subcorpus, before filtering.
PUBLISHED_TOKENS = {
    "court": 285_252_442,
    "fiction": 253_321_894,
    "news": 2_172_526_177,
    "social": 63_472_353,
    "wikipedia": 499_603_082,
}
PUBLISHED_SENTENCES = 156_053_481  # corpus total after filtering; not published per domain
# Sentences per domain, ESTIMATED as PUBLISHED_SENTENCES * the domain's share of
# PUBLISHED_TOKENS (rounded). The paper gives no per-domain sentence counts.
ESTIMATED_SENTENCES = {
    "court": 13_595_676,
    "fiction": 12_073_805,
    "news": 103_546_748,
    "social": 3_025_214,
    "wikipedia": 23_812_037,
}


def ubertext_url(domain: str) -> str:
    """Sentence-split text_only file for one UberText 2.0 subcorpus."""
    return (
        "https://lang.org.ua/static/downloads/ubertext2.0/"
        f"{domain}/sentenced/ubertext.{domain}.filter_rus_gcld+short.text_only.txt.bz2"
    )


def load_data(
    out_path: Path,
    metadata_path: Path,
    *,
    fraction: float,
) -> int:
    """Download each domain, append to JSONL, and free that domain before the next.

    Each line is one ``{"line_id", "text", "domain"}`` record. Each domain keeps
    ``round(fraction * ESTIMATED_SENTENCES[domain])`` sentences (all lines at 1).

    Returns the number of rows written.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    caps = {
        domain: 0 if fraction == 1 else max(1, round(fraction * count))
        for domain, count in ESTIMATED_SENTENCES.items()
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    next_id = 1
    total = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as writer:
        for offset, (domain, cap) in enumerate(caps.items()):
            count, next_id = _write_domain(
                writer,
                domain,
                cap,
                start_id=next_id,
                seed=RANDOM_SEED + offset,
            )
            total += count
            print(f"downloaded {count} {domain} sentences")
            gc.collect()

    if total == 0:
        raise RuntimeError("UberText download produced no sentences")

    _write_metadata(metadata_path, fraction=fraction, caps=caps)
    print(f"loaded {total} rows -> {out_path}")
    return total


def _write_metadata(metadata_path: Path, *, fraction: float, caps: dict[str, int]) -> None:
    payload = {
        "corpus": "UberText 2.0",
        "page": "https://lang.org.ua/en/ubertext/",
        "citation": "Chaplynskyi, 2023, Introducing UberText 2.0, UNLP",
        "layer": "sentenced text_only filter_rus_gcld+short",
        "published_sentences": PUBLISHED_SENTENCES,
        "published_tokens": 2_489_454_148,
        "published_sentenced_file_mb": {
            "court": 300,
            "fiction": 398,
            "news": 3400,
            "social": 87,
            "wikipedia": 803,
        },
        "published_tokens_by_domain": PUBLISHED_TOKENS,
        "estimated_sentences_by_domain": ESTIMATED_SENTENCES,
        "estimated_sentences_method": (
            "published_sentences * domain share of published_tokens_by_domain (preprint Table 1)"
        ),
        "files": {domain: ubertext_url(domain) for domain in ESTIMATED_SENTENCES},
        "fraction": fraction,
        "sample_target_by_domain": caps,
        "scan_factor": SCAN_FACTOR,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"corpus metadata -> {metadata_path}")


def _write_domain(
    writer: TextIO,
    domain: str,
    cap: int,
    *,
    start_id: int,
    seed: int,
) -> tuple[int, int]:
    """Append one domain in chunks. Returns (rows_written, next_line_id)."""
    lines: list[str] = []
    next_id = start_id
    written = 0

    def flush() -> None:
        nonlocal written
        if not lines:
            return
        writer.writelines(lines)
        written += len(lines)
        lines.clear()

    try:
        for text in iter_domain(domain, cap, seed=seed):
            record = {"line_id": next_id, "text": text, "domain": domain}
            lines.append(json.dumps(record, ensure_ascii=False) + "\n")
            next_id += 1
            if len(lines) >= _WRITE_CHUNK:
                flush()
    except OSError as exc:
        raise RuntimeError(f"could not download {ubertext_url(domain)}") from exc

    flush()
    if written == 0:
        raise RuntimeError(f"no sentences in {ubertext_url(domain)}")
    return written, next_id


def iter_domain(domain: str, cap: int, *, seed: int) -> Iterator[str]:
    """Yield sentences for one domain. Cap <= 0 streams the whole file."""
    if cap <= 0:
        yield from page_lines(ubertext_url(domain))
        return
    yield from fetch_domain(domain, cap, seed=seed)


def fetch_domain(domain: str, cap: int, *, seed: int) -> list[str]:
    """Reservoir-sample one sentenced export. Cap must be positive."""
    if cap <= 0:
        raise ValueError("fetch_domain requires a positive cap; use iter_domain to stream")
    url = ubertext_url(domain)
    scan = cap * SCAN_FACTOR
    kept: list[str] = []
    seen = 0
    rng = np.random.default_rng(seed)
    try:
        for text in page_lines(url):
            seen += 1
            if len(kept) < cap:
                kept.append(text)
            else:
                pick = int(rng.integers(0, seen))
                if pick < cap:
                    kept[pick] = text
            if seen >= scan:
                break
    except OSError as exc:
        raise RuntimeError(f"could not download {url}") from exc
    if not kept:
        raise RuntimeError(f"no sentences in {url}")
    return kept


def page_lines(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "nlp-speech-recognition-xyzh"})
    decompressor = bz2.BZ2Decompressor()
    pending = b""
    with urllib.request.urlopen(request, timeout=120) as response:
        while True:
            chunk = response.read(1 << 16)
            if not chunk:
                break
            try:
                pending += decompressor.decompress(chunk)
            except EOFError:
                break
            while b"\n" in pending:
                raw, pending = pending.split(b"\n", 1)
                text = raw.decode("utf-8", errors="replace").strip()
                if text:
                    yield text
    tail = pending.decode("utf-8", errors="replace").strip()
    if tail:
        yield tail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="01_get_data", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=0.001)
    args = parser.parse_args(argv)
    load_data(args.out, args.metadata, fraction=args.fraction)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
