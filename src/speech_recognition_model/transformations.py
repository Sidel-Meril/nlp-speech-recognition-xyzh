"""Frame transformations used by the stage 02 sklearn pipeline.

``models/speech_preprocessor.joblib`` pickles references to these functions, so
they live in an importable module and keep stable names here.
"""

from __future__ import annotations

import html
import json
import re
import zlib
from functools import cache, reduce
from itertools import count
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import pandera.pandas as pa
from nltk.tokenize import PunktTokenizer, word_tokenize
from num2words import num2words
from pandera.io.pandas_io import from_yaml

from speech_recognition_model.config import (
    ABBREVIATIONS_PATH,
    DATA_CONTRACT_PATH,
    N_CANDIDATES,
    RAW_COLUMNS,
)

_UNK = "<unk>"
_CANDIDATE_COLUMNS = [f"candidate_{index}" for index in range(N_CANDIDATES)]

# 1. Text cleaning, the first text step: invisible characters, markup, contacts and links that
# a simple "delete to the next space" rule misses or damages, then control characters. Order
# matters: entities are decoded after tags are removed, e-mails go before bare domains, links
# before phone numbers.
_URL_TLDS = "com|net|org|ua|ru|info|io|me|ly|gov|edu|tv|fm"
_CLEAN_RULES = (
    # Soft hyphen and zero-width characters sit inside words: delete them, do not split.
    (r"[\u00ad\u200b-\u200d\u2060\ufeff]", ""),
    # C1 controls (cp1252 debris), direction marks, line and paragraph separators.
    (r"[\x80-\x9f\u200e\u200f\u2028\u2029]", " "),
    # A tag starts with a letter or "/": "<...>" (an editorial cut) is not markup.
    (r"</?[A-Za-z][^<>]{0,200}>", " "),
    # Known HTML entities are decoded; unknown ones ("Ernst&Young;") stay as they are.
    (r"&(?:#\d{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z]{2,8});", lambda m: html.unescape(m.group(0))),
    (r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", " "),
    (r"(?<!\w)@\w+", " "),
    # A link with a scheme or www continues across "dot space" while the next word starts with
    # a Latin letter or digit: "https://reyestr. court. gov. ua/Review/1".
    (r"(?:https?://|www\.)\S*(?:(?<=\.)\s+[a-z0-9]\S*)*", " "),
    (rf"(?<![\w@.])(?i:[a-z0-9-]+\.)+(?i:{_URL_TLDS})\b(?:/\S*)?", " "),
    # Ukrainian phone numbers: optional +38 or 8, a 0XX code, seven digits. A number glued to a
    # word ("дзвоніть0501234567", "моб+380671234567") is removed too. Only a digit on either
    # side blocks a match, so a longer digit run inside a contract or registry number
    # ("SAMDNWFD0070089716800") is not cut into a phone number.
    (r"(?<!\d)(?:\+?38|8)?[\s-]?\(?0\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)", " "),
    # NFKC would turn "\u21165" into "No5" and then the token "nonum"; speech says the word.
    (r"\u2116", " \u043d\u043e\u043c\u0435\u0440 "),
    # The remaining C0 control characters.
    (r"[\x00-\x1f\x7f]", " "),
)
# 2. Unicode: combining stress / grave marks left after NFKC.
_COMBINING_ACCENTS = r"[\u0300\u0301]"
# 4. Punctuation: fold apostrophes, quotes, dashes; collapse terminator runs.
_PUNCT_RULES = (
    (r"[’ʼ`ʹ′‘]", "'"),
    (r"[«»„“”‟]", '"'),
    (r"[‐‑‒–—―−]", "-"),
    (r"\.{2,}", "."),
    (r"([.!?])[.!?]+", r"\1"),
)
# 5. Sentence segmentation: NLTK Punkt, run on cased text so capitals mark sentence
# starts. NLTK ships no Ukrainian Punkt model; the Russian one (Cyrillic, close
# orthography) gets the Ukrainian abbreviations from ABBREVIATIONS_PATH (lang-uk
# ukrainian-abbreviations-dictionary) added: every space-separated part ending in a period,
# lowercased, without that period ("авт. арк." -> "авт", "арк").
# The dictionary lists these without a period (standard spelling), but news text often writes
# "5 млн. грн."; they are added so that period does not end the sentence.
_EXTRA_ABBREVIATIONS = frozenset({"грн", "млн", "млрд", "смт"})
# 5a. Abbreviation expansion, after segmentation (Punkt still sees the abbreviation periods)
# and before tokenization: "вул. Шевченка" -> "вулиця Шевченка", "5 млн" -> "5 мільйон".
# Skipped: abbreviations with several meanings ("ст.", "с.", "проф."), single letters without a
# period ("г", "с"), all-caps forms ("К." Київ clashes with initials; "ТОВ", "АЕС"), and the
# entries whose definition is not longer than the abbreviation (swapped pairs such as
# "ББК"). Definitions drop parenthesized variants and a repeated outer word: the dictionary
# writes "т. д." as "і так далі і" for the "і" in front of it.
_PARENTHESES = re.compile(r"\s*\([^)]*\)")
# 5b. Numbers to words, after abbreviation expansion ("5%" -> "5 відсоток") and before
# tokenization: every ASCII digit run (NFKC has folded the other digits) becomes Ukrainian
# cardinal words from num2words ("2025" -> "дві тисячі двадцять п'ять"), so speech-like
# tokens reach the language model instead of a "num" placeholder. A run with a leading zero
# ("007") or beyond num2words' range is read digit by digit, as it is spoken. The words are
# space-padded: digits glued to letters ("№902-Г", "SAMDNWFD007...") split off. Separators
# stay: "12,5" reads "дванадцять п'ять" and "12 345" reads "дванадцять триста сорок п'ять".
_DIGIT_RUN = re.compile(r"[0-9]+")
_NUMBER_LANG = "uk"
# 6. Tokenization: NLTK word_tokenize splits words from punctuation. Sentences are already
# segmented (step 5), so preserve_line=True skips its own Punkt pass; the language is the same
# Russian Punkt model step 5 uses (NLTK has no Ukrainian one).
# Before it: collapse apostrophes and rejoin spaced ones. ASR hypotheses write
# "п ' ятирічний" for "п'ятирічний"; the tokenizer would split off the lone "'" and
# leave two common tokens ("п ятирічний"). normalize_punctuation has already turned quotation
# marks into '"', so a lone "'" is almost always an apostrophe in Ukrainian. Spaces are
# required on both sides: "кафе 'п'ять'" has an edge apostrophe after a real word boundary and
# must not become "кафе'п'ять".
_PRE_TOKEN_RULES = (
    (r"'+", "'"),
    (r"(?<=\w) +' +(?=\w)", "'"),
)
_TOKENIZER_LANG = "russian"
# After it: keep Ukrainian letters and the Latin ones that occur in Ukrainian text (either
# case; lowercase runs next), apostrophes and hyphens; drop apostrophes at token edges. A
# hyphen stays only between two letters, so compounds keep one token ("по-європейськи",
# "будь-який", "з-під", as the ASR references write them); a dash between words ("Вайлдер -
# Ортіс", folded by step 3) or at a token edge ("902-Г" after 5b) becomes a space. Digits
# were spelled out in step 5b, so none reach this point.
_TOKEN_RULES = (
    (r"[^a-zA-Zа-яА-ЯіїєґІЇЄҐ'-]", " "),
    (r"(?<!\S)'+|'+(?!\S)", ""),
    (r"(?<![^\W\d_])-+|-+(?![^\W\d_])", " "),
)


def _replace_all(text: pd.Series, rules: tuple[tuple[str, str], ...]) -> pd.Series:
    return reduce(lambda acc, rule: acc.str.replace(*rule, regex=True), rules, text)


def _squeeze(text: pd.Series) -> pd.Series:
    return text.str.replace(r"\s+", " ", regex=True).str.strip()


def clean_text(frame: pd.DataFrame) -> pd.DataFrame:
    """Step 1: regex clean of invisible characters, markup, e-mails, handles, links, phone
    numbers, the numero sign and C0 control characters."""
    return frame.assign(text=_squeeze(_replace_all(frame["text"].astype("string"), _CLEAN_RULES)))


def normalize_unicode(frame: pd.DataFrame) -> pd.DataFrame:
    """Step 2: NFKC (composed letters, ASCII digits, "..." for "…") minus stress marks."""
    text = frame["text"].str.normalize("NFKC").str.replace(_COMBINING_ACCENTS, "", regex=True)
    return frame.assign(text=text)


def lowercase(frame: pd.DataFrame) -> pd.DataFrame:
    """Step 7: lowercase (after segmentation and tokenization, which use case)."""
    return frame.assign(text=frame["text"].str.lower())


def normalize_punctuation(frame: pd.DataFrame) -> pd.DataFrame:
    """Step 3: one apostrophe, quote and dash form; single sentence terminators."""
    return frame.assign(text=_squeeze(_replace_all(frame["text"], _PUNCT_RULES)))


def load_abbreviations(path: Path = ABBREVIATIONS_PATH) -> frozenset[str]:
    """Punkt abbreviation types (lowercase, no final period) from the dictionary JSON."""
    entries = json.loads(path.read_text(encoding="utf-8"))
    return frozenset(
        part[:-1].lower()
        for entry in entries
        for part in entry["abbr"].split()
        if part.endswith(".") and len(part) > 1
    )


@cache
def _punkt() -> PunktTokenizer:
    """Ukrainian Punkt sentence tokenizer; fetches ``punkt_tab`` on first use."""
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    tokenizer = PunktTokenizer("russian")
    tokenizer._params.abbrev_types.update(load_abbreviations() | _EXTRA_ABBREVIATIONS)
    return tokenizer


def segment_sentences(frame: pd.DataFrame) -> pd.DataFrame:
    """Step 4: one row per sentence (Punkt).

    ``line_id`` is replaced by a running ``sentence_id``.
    """
    text = frame["text"].astype("string").fillna("")
    sentences = pd.Series([_punkt().tokenize(line) for line in text], index=frame.index)
    exploded = frame.assign(text=sentences).explode("text", ignore_index=True)
    return (
        exploded.drop(columns="line_id")
        .assign(sentence_id=np.arange(1, len(exploded) + 1, dtype="int64"))
        .loc[:, ["sentence_id", "text", "domain"]]
    )


def _definition(defn: str) -> str:
    words = _PARENTHESES.sub("", defn).split()
    if len(words) > 2 and words[0] == words[-1]:
        words = words[1:-1]
    return " ".join(words)


def _expandable(abbr: str, defn: str) -> bool:
    letters = sum(char.isalpha() for char in abbr)
    single_bare = letters == 1 and not abbr.endswith(".")
    return len(defn) > len(abbr) and not abbr.isupper() and not single_bare


@cache
def _abbreviation_expander(
    path: Path = ABBREVIATIONS_PATH,
) -> tuple[re.Pattern[str], dict[str, str]]:
    """Regex over the expandable abbreviations and their definitions keyed without spaces.

    Lowercase abbreviations of two or more letters also match capitalized ("Вул.").
    """
    senses: dict[str, set[str]] = {}
    for entry in json.loads(path.read_text(encoding="utf-8")):
        senses.setdefault(entry["abbr"], set()).add(_definition(entry["defn"]))
    unique = {abbr: next(iter(defns)) for abbr, defns in senses.items() if len(defns) == 1}
    expansions = {abbr: defn for abbr, defn in unique.items() if _expandable(abbr, defn)}
    forms = dict(expansions)
    forms.update(
        {
            abbr[0].upper() + abbr[1:]: defn
            for abbr, defn in expansions.items()
            if abbr[0].islower() and sum(char.isalpha() for char in abbr) > 1
        }
    )
    alternatives = "|".join(
        r"\s*".join(re.escape(part) for part in form.split())
        for form in sorted(forms, key=len, reverse=True)
    )
    # Not inside a word before; after, either the match ended on a period or no word follows.
    pattern = re.compile(rf"(?:(?<![\w.-])|(?=\W))(?:{alternatives})(?:(?<=\.)|(?!\w))")
    return pattern, {form.replace(" ", ""): defn for form, defn in forms.items()}


def expand_abbreviations(frame: pd.DataFrame) -> pd.DataFrame:
    """Step 5a: dictionary abbreviations to their full words (``ABBREVIATIONS_PATH``)."""
    pattern, definitions = _abbreviation_expander()
    text = frame["text"].astype("string").str.replace(
        pattern,
        lambda match: f" {definitions[re.sub(r'\s+', '', match[0])]} ",
        regex=True,
    )
    return frame.assign(text=_squeeze(text))


@cache
def _number_words(digits: str) -> str:
    """Ukrainian words for one ASCII digit run; digit by digit for "0..." or out of range."""
    if len(digits) == 1 or not digits.startswith("0"):
        try:
            return num2words(int(digits), lang=_NUMBER_LANG)
        except (KeyError, OverflowError):
            pass
    return " ".join(num2words(int(digit), lang=_NUMBER_LANG) for digit in digits)


def spell_numbers(frame: pd.DataFrame) -> pd.DataFrame:
    """Step 5b: ASCII digit runs to Ukrainian cardinal words (num2words)."""
    text = frame["text"].astype("string").str.replace(
        _DIGIT_RUN, lambda match: f" {_number_words(match[0])} ", regex=True
    )
    return frame.assign(text=_squeeze(text))


def tokenize(frame: pd.DataFrame) -> pd.DataFrame:
    """Step 5: NLTK ``word_tokenize`` word tokens separated by single spaces."""
    text = _replace_all(frame["text"].astype("string").fillna(""), _PRE_TOKEN_RULES)
    joined = pd.Series(
        [
            " ".join(word_tokenize(line, language=_TOKENIZER_LANG, preserve_line=True))
            for line in text.tolist()
        ],
        index=frame.index,
        dtype="string",
    )
    return frame.assign(text=_squeeze(_replace_all(joined, _TOKEN_RULES)))


def to_plain_text(frame: pd.DataFrame) -> pd.DataFrame:
    """Step 9: plain Python ``str`` text, contiguous index."""
    return frame.assign(text=frame["text"].astype(str)).reset_index(drop=True)


def transform_text(
    text: object,
    contract_path: Path = DATA_CONTRACT_PATH,
) -> str | None:
    """Normalize one already-segmented sentence with steps 1-3 and 5-9 (with 5a and 5b).

    ``None`` if it is not text or the data contract (step 8) drops it.
    """
    if not isinstance(text, str):
        return None
    frame = reduce(
        lambda acc, step: step(acc),
        (
            clean_text,
            normalize_unicode,
            normalize_punctuation,
            expand_abbreviations,
            spell_numbers,
            tokenize,
            lowercase,
        ),
        pd.DataFrame({"text": [text]}),
    )
    kept = to_plain_text(validate(frame, contract_path=contract_path))
    return None if kept.empty else kept.at[0, "text"]


def prepare_raw(frame: pd.DataFrame) -> pd.DataFrame:
    """Select raw columns and strip the string ones (lowercase ``domain``).

    ``text`` keeps its case: sentence segmentation and tokenization use it.
    """
    return frame.loc[:, RAW_COLUMNS].assign(
        text=lambda f: f["text"].astype("string").str.strip(),
        domain=lambda f: f["domain"].astype("string").str.lower().str.strip(),
    )


@cache
def _load_contract(contract_path: Path) -> pa.DataFrameSchema:
    """The YAML data contract as written; every check, including the token range, is in it."""
    return from_yaml(contract_path.read_text(encoding="utf-8"))


def validate(frame: pd.DataFrame, contract_path: Path = DATA_CONTRACT_PATH) -> pd.DataFrame:
    """Step 8: sentence data contract; drops rows that fail a check (``drop_invalid_rows``).

    The pipeline passes every contract column. ``transform_text`` passes only ``text``,
    so the schema is narrowed to the contract columns present in ``frame``.
    """
    schema = _load_contract(contract_path)
    present = [column for column in schema.columns if column in frame.columns]
    if len(present) < len(schema.columns):
        schema = schema.select_columns(present)
    return schema.validate(frame.loc[:, present], lazy=True)


def build_nbest(reference: pd.Series, sentence_id: pd.Series) -> pd.DataFrame:
    """Reference plus deletion/swap/substitution/insertion variants, shuffled per sentence.

    The shuffle is seeded by ``sentence_id``; ``gold_slot`` points at the reference.
    """
    candidates: list[list[str]] = []
    gold: list[int] = []
    for sentence, sid in zip(reference.astype(str), sentence_id, strict=True):
        tokens = sentence.split()
        if len(tokens) < 2:
            raise ValueError("n-best needs at least two tokens")
        mid = len(tokens) // 2
        at = min(len(tokens) // 3, len(tokens) - 2)
        variants = (
            tokens,
            [*tokens[:mid], *tokens[mid + 1 :]],
            [*tokens[:at], tokens[at + 1], tokens[at], *tokens[at + 2 :]],
            [*tokens[:mid], _UNK, *tokens[mid + 1 :]],
            [*tokens[:mid], _UNK, *tokens[mid:]],
        )
        unique = list(dict.fromkeys(" ".join(variant) for variant in variants))
        pads = (" ".join(tokens + [_UNK] * extra) for extra in count(1))
        while len(unique) < N_CANDIDATES:
            unique.append(next(pad for pad in pads if pad not in unique))
        seed = zlib.crc32(str(int(sid)).encode("utf-8"))
        order = np.random.default_rng(seed).permutation(N_CANDIDATES)
        candidates.append([unique[index] for index in order])
        gold.append(int(np.argmin(order)))
    return pd.DataFrame(candidates, columns=_CANDIDATE_COLUMNS, index=reference.index).assign(
        gold_slot=gold
    )


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Plain-text sentences -> modeling columns plus the synthetic n-best."""
    if frame.empty:
        raise RuntimeError("preprocessing removed every UberText sentence")
    base = (
        frame.reset_index(drop=True)
        .rename(columns={"text": "reference"})
        .assign(token_count=lambda f: f["reference"].str.split().str.len())
    )
    return pd.concat([base, build_nbest(base["reference"], base["sentence_id"])], axis=1)
