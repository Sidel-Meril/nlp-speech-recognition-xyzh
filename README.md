# UberText n-gram rescoring for Ukrainian ASR

A speech recognizer often outputs several candidate transcripts (an n-best list) for one utterance. This
project trains a classical KenLM n-gram language model on the Ukrainian corpus
[UberText 2.0](https://lang.org.ua/en/ubertext/) and uses it to pick the most fluent candidate: the one
with the lowest perplexity. It then measures how often that pick is the reference transcript.

- **Train:** a domain-stratified sample of UberText 2.0 (news, fiction, wikipedia, social, court).
- **Test:** `data/ua_asr_hypotheses_500.jsonl`, 500 real ASR utterances, each with a reference and
  8 hypotheses.
- **Baseline:** stage 06 rescores the same lists with a local Qwen3.5-4B LLM and compares it with KenLM.

The pipeline is a DVC DAG. Nothing connects to a database. The DVC remote `demo` is the local folder
`dvc-remote/`.

## Results

| | Value |
|---|---|
| Best tuned model | 2-gram, 100K training sentences (`reports/best_params.json`) |
| Exact-match accuracy on the 500 ASR utterances | 0.86 (`reports/evaluation_test.json`) |
| KenLM scoring time | ≈0.23 ms per utterance, CPU |

In `reports/llm_comparison_test.json`, KenLM scores 0.868 and Qwen3.5-4B scores 0.772. Qwen takes about
1.6 s per utterance and needs about 3 GB of VRAM.

## Pipeline

| Stage | Script | What it does | Main outputs |
|---|---|---|---|
| `get_train_corpus` | `01_get_data.py` | Downloads a stratified sample of the UberText 2.0 sentenced exports | `data/raw_ubertext.jsonl`, `data/corpus_metadata.json` |
| `engineer` | `02_engineer.py` | Normalizes text, validates columns, builds synthetic n-best lists, normalizes the ASR test file | `data/sentences.jsonl`, `data/ua_asr_test.jsonl`, `models/speech_preprocessor.joblib` |
| `tune` | `03_tune.py` | Optuna grid over n-gram order × corpus size, scored on the ASR file | `reports/best_params.json`, `reports/experiments/`, study plots |
| `train` | `04_train.py` | Trains KenLM at the best parameters | `models/speech_kenlm.joblib`, `models/kenlm/`, `reports/training_card.json` |
| `eval` | `05_eval.py` | Scores the 500 ASR utterances | `reports/evaluation_test.json`, `reports/typical_errors_test.json`, `reports/samples_test.jsonl`, `reports/plots/*_test.png` |
| *(not in DVC)* | `06_llm_eval.py` | Rescores the same file with Qwen3.5-4B and compares it with KenLM | `reports/llm_*_test.json*`, `reports/plots/kenlm_vs_llm_test.png` |

All scripts live in `src/speech_recognition_model/`. Artifact paths and CLI arguments are defined in
`dvc.yaml`.

## Setup

Requirements:

- Linux or WSL. KenLM's C++ tools and the pipeline run there.
- [uv](https://docs.astral.sh/uv/) and Python 3.13.
- A KenLM C++ build ([kpu/kenlm](https://github.com/kpu/kenlm)) that provides `lmplz` and
  `build_binary`:

  ```bash
  sudo apt-get install -y build-essential cmake libboost-all-dev zlib1g-dev libbz2-dev liblzma-dev
  git clone --depth 1 https://github.com/kpu/kenlm.git ~/kenlm
  cmake -S ~/kenlm -B ~/kenlm/build -DCMAKE_BUILD_TYPE=Release
  cmake --build ~/kenlm/build -j"$(nproc)"
  ```

Install and configure:

```bash
uv sync --extra train      # or: make install
cp .env.example .env       # then set KENLM_BIN=/home/<you>/kenlm/build/bin
```

Set `KENLM_BIN` (or `KENLM_ROOT`) in `.env`. Do not set `PATH` there. The `tune` and `train` stages read
`.env` through `uv run --env-file .env`.

> **Windows + WSL on one checkout:** `.venv` belongs to whichever OS created it. If you run `uv` from
> Windows on a checkout that WSL uses, uv rebuilds `.venv` and breaks a running `dvc repro`. Run every
> `uv` command from WSL, or give each OS its own venv with `UV_PROJECT_ENVIRONMENT`.

## Run

Run the whole pipeline (stages 01–05):

```bash
uv run dvc repro           # or: make dvc-repro
```

Run one stage and the stages it depends on:

```bash
uv run dvc repro eval      # any stage name from the table above
```

Run the LLM comparison after `eval`:

```bash
uv sync --extra train --extra qwen
make llm-eval              # add --limit N to the script to score only the first N utterances
```

PyPI ships a CPU build of `llama-cpp-python`. For a GPU build, see the comment above the `qwen` extra in
`pyproject.toml`.

Run the checks:

```bash
make lint                  # uv run ruff check src tests
make test                  # uv run --extra train pytest
```

Push artifacts to the DVC remote:

```bash
uv run dvc push
```

## Using the saved model

```python
from speech_recognition_model import load_model, load_preprocessor
from speech_recognition_model.transformations import transform_text

model = load_model()["model"]          # KenLMModel
sent = transform_text("Сьогодні гарна погода!")

model.logprob(sent)                    # log10 P(sent) with <s> and </s>
model.perplexity(sent)                 # 10 ** (-logprob / number of words)
model.logprob(sent, order=2)           # history truncated to order - 1 words
model.select_best([sent, "..."])       # lowest perplexity wins; a tie keeps the earlier candidate

load_preprocessor()                    # sklearn Pipeline from stage 02
```

`load_model()` looks for the model in this order:

1. The path passed as an argument.
2. `SPEECH_LM_MODEL` from the environment.
3. `models/speech_kenlm.joblib`.
4. The DVC remote named in `.dvc/config`, cached locally by md5.

An `s3://` remote needs `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. `.env.example` lists the other
optional `SPEECH_LM_*` variables.

## Details

### Training corpus

UberText 2.0 (Chaplynskyi, 2023) has 156,053,481 sentences and 2,489,454,148 tokens. Stage 01 downloads
the sentenced `text_only` exports:

```text
https://lang.org.ua/static/downloads/ubertext2.0/<domain>/sentenced/ubertext.<domain>.filter_rus_gcld+short.text_only.txt.bz2
```

`dvc.yaml` runs stage 01 with `--fraction 0.001`. Each domain keeps `round(fraction × estimated
sentences)`, about 156K sentences in total: news ≈103.5K, wikipedia ≈23.8K, court ≈13.6K, fiction ≈12.1K,
social ≈3.0K.

The per-domain counts are estimates. The preprint publishes only the total sentence count, so stage 01
splits the total by each domain's share of tokens. Each domain is reservoir-sampled from its first
`cap × SCAN_FACTOR` non-empty lines, not from the whole file. Pass `--fraction 1` to read every line.

### Preprocessing

`02_engineer.py` builds a sklearn `Pipeline` from the steps in `transformations.py`:
`prepare` → `data_contract` → `normalize` → `features`.

- `data_contract` validates columns against `data_contract.yaml`.
- `features` builds five shuffled candidates per sentence: the reference, a deletion, a swap, an `<unk>`
  substitution, and an `<unk>` insertion.
- `gold_slot` marks the reference's position. It is a log column, not a model input.

The pipeline is saved to `models/speech_preprocessor.joblib`. Stage 05 applies the same `transform_text`
rules to the ASR file.

### Tuning

Stage 03 runs an Optuna `GridSampler` over 15 trials:

- n-gram order: 1, 2, 3
- training sentences: 1K, 5K, 10K, 50K, 100K

Each trial draws exactly `n_sentences` sentences, stratified by domain. It trains KenLM on that sample and
scores accuracy on `data/ua_asr_test.jsonl`. KenLM's `kenlm.Model` needs at least a bigram, so order 1
keeps the ARPA file and is scored by `UnigramModel`.

Each trial writes `reports/experiments/trial_NNN_o<ngram>_n<size>/`, which contains `trial_card.json`,
`evaluation_test.json`, `typical_errors_test.json`, `samples_test.jsonl`, and `plots/`. The study is
stored in `reports/speech_kenlm.db` and resumes from there. Study plots go to
`reports/plots/{optimization_history,param_importances,parallel_coordinate,parameter_slice}.html`.

Stage 04 reads `reports/best_params.json` and draws the same split for the final model. Without
`--params`, it falls back to `--ngram 2 --corpus-fraction 0.25`.

### Metrics

`metrics.score_model` scores an n-best table and reports:

| Metric | Meaning |
|---|---|
| `accuracy` | Exact-match accuracy of the selected candidate |
| `roc_auc` | Whether the reference outranks the other candidates |
| `candidate_logprob`, `candidate_perplexity` | Mean log10 probability and perplexity of the selected candidate |
| `accuracy_by_ngram`, `perplexity_by_ngram` | The same model with its history truncated to orders 1–3 (`null` above the model's order) |
| `error_counts` | Misses by edit type |
| `n_samples` | Rows scored |
| `runtime_seconds`, `runtime_ms_per_sample` | Wall-clock scoring time |
| `memory_peak_mb`, `memory_rss_mb`, `memory_scoring_mb` | Process memory: peak, at the end, and growth during scoring |
| `gpu_memory_mb` | GPU memory; `null` for KenLM |

`reports/evaluation_test.json` also has `n_train`, `n_test`, and the five most confident misses
(`typical_errors@5`). `reports/typical_errors_test.json` lists the 12 most confident misses, with error
types deletion, insertion, transposition, substitution, or other.
`reports/training_card.json` records the corpus sample, the KenLM run, and the same metrics on the
synthetic training n-best.

Stage 05 writes these charts to `reports/plots/`:

```text
accuracy_by_ngram_test.png          exact-match accuracy at orders 1-3
accuracy_vs_dataset_size_test.png   accuracy vs. training sentences per order, final model circled
perplexity_by_ngram_test.png        mean reference perplexity at orders 1-3
perplexity_distributions_test.png   log10 perplexity of selected vs. rejected candidates
error_categories_test.png           misses by edit type
```

### KenLM vs. an LLM

`06_llm_eval.py` loads `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`) through `llama-cpp-python`.

1. Each candidate gets the same `transform_text` normalization that KenLM sees.
2. The LLM scores each candidate as the sum of its token log probabilities after a short fixed prompt.
   A closing newline token stands in for `</s>`.
3. The candidate with the lowest per-word perplexity wins, the same rule KenLM uses.

The stage writes:

- `llm_evaluation_test.json`: Qwen's metrics, plus load time and model size.
- `llm_comparison_test.json`: both models side by side, with accuracy delta, slowdown, memory and size
  ratios, and how often the two models agree.
- `llm_samples_test.jsonl`: per-utterance scores.
- `kenlm_vs_llm_test.png`: the comparison chart.

## Notebooks

- `notebooks/data-quality-audit.ipynb` (and `.pdf`): data-quality audit of the inputs, with the Pandera
  contract in `notebooks/pandera-contract.yaml`.
- `notebooks/report.ipynb` (and `.pdf`): project report built from the pipeline outputs.

Open them from the repo root after `uv sync --extra train`.

## Layout

```text
src/speech_recognition_model/
  01_get_data.py … 06_llm_eval.py   pipeline stages
  config.py                         column roles, constants, contract path
  data_contract.yaml                pandera schema for the raw columns
  transformations.py                text normalization and the sklearn pipeline steps
  model.py                          KenLMModel, UnigramModel, load_model, load_preprocessor
  metrics.py  plots.py  utils.py
data/        inputs and engineered tables (abbreviations.json, ua_asr_hypotheses_500.jsonl)
models/      joblib bundles and KenLM binaries
reports/     metrics, typical errors, tuning experiments, plots/
notebooks/   audit and report notebooks
tests/       pytest suite
dvc.yaml     stage definitions; Makefile mirrors some of them
```
