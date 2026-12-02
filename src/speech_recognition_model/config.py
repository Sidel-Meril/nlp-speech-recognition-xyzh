from __future__ import annotations

import re
from pathlib import Path

import yaml

PACKAGE = Path(__file__).resolve().parent


def project_root() -> Path:
    """Repository root in the source tree, otherwise the current directory."""
    candidate = PACKAGE.parent.parent
    if PACKAGE.parent.name == "src" and (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.cwd()


ROOT = project_root()

DATA_CONTRACT_PATH = PACKAGE / "data_contract.yaml"

# Ukrainian abbreviations for sentence segmentation, committed to git. Source:
# https://raw.githubusercontent.com/lang-uk/ukrainian-abbreviations-dictionary/main/abbreviations.json
ABBREVIATIONS_PATH = ROOT / "data" / "abbreviations.json"

RAW_COLUMNS = ["line_id", "text", "domain"]

# Modeling-table roles (pandera YAML is flat columns only).
MODELING_KEY = "sentence_id"
MODELING_TARGET = "reference"
MODELING_FEATURES = ["domain", "token_count"]
MODELING_COLUMNS = [
    "sentence_id",
    "reference",
    "domain",
    "token_count",
    "candidate_0",
    "candidate_1",
    "candidate_2",
    "candidate_3",
    "candidate_4",
    "gold_slot",
]

# Training config (UberText corpus only);
NGRAM = 2
CORPUS_FRACTION = 0.25

# Tuning grid (stage 03): n-gram order by training-corpus sentence count;
TUNE_NGRAMS = (1, 2, 3)
TUNE_SIZES = (1_000, 5_000, 10_000, 50_000, 100_000)


def contract_token_range(contract_path: Path = DATA_CONTRACT_PATH) -> tuple[int, int]:
    """(min, max) sentence tokens from the ``text`` ``str_matches`` check of the contract."""
    contract = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    pattern = contract["columns"]["text"]["str_matches"]
    low, high = re.search(r"\{(\d+),(\d+)\}", pattern).groups()
    return int(low) + 1, int(high) + 1


# Sentence token range; set in the data contract, read here for reports and notebooks.
MIN_TOKENS, MAX_TOKENS = contract_token_range()

# Synthetic n-best size for the UberText modeling table;
N_CANDIDATES = 5

RANDOM_SEED = 7
