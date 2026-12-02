---
name: explain-typical-errors
description: >-
  Explains why the KenLM rescorer picked a wrong ASR candidate for each entry of a
  typical-errors file (reports/typical_errors_<split>.json from stage 05) and writes
  typical_errors_explained.json beside it. Every explanation is backed by measured
  evidence: per-word KenLM log probabilities, n-gram backoff, OOV words, corpus counts,
  the selection rule, and the competing candidates. Use when the user asks why the model
  got these errors wrong, to explain or analyze typical errors, or for
  typical_errors_explained.json.
---

# Explain typical errors

Inputs:

- **Errors file**: a JSON file with an `errors` list. Each entry has `sentence_id`,
  `reference`, `selected`, `error_type`, `perplexity_reference`, `perplexity_selected`.
  Default: `reports/typical_errors_test.json`.
- **Model**: default `models/speech_kenlm.joblib`, the model that produced the errors file.
  If the errors file is older than the model (`dvc.lock` or file times), say so: the
  evidence would describe a different model than the one that made the errors.

Output: `typical_errors_explained.json` in the same directory as the errors file.

## How the model chooses

Read `src/speech_recognition_model/model.py` and `metrics.py` before explaining anything.
Today `select_best` picks the candidate with the **lowest per-word perplexity**,
`10 ** (-log10 P(sentence + </s>) / n_words)`. Total probability is divided by the word count.
That matters, because a candidate with **more words** can win while being **less probable as a
whole**. If the code has changed, explain against the code as it is now.

## Workflow

### 1. Compute the evidence

Run inside WSL. The project `.venv` is a Linux venv: never run `uv` from Windows in this repo.

```bash
uv run --extra train python .claude/skills/explain-typical-errors/evidence.py \
  --errors <errors file> --model models/speech_kenlm.joblib \
  --test-table data/ua_asr_test.jsonl --corpus data/sentences.jsonl \
  --out .cache/typical_errors_evidence.json
```

For each error, `.cache/typical_errors_evidence.json` gives:

- `diff`: the token edit from reference to selected (`replace`, `insert`, `delete`).
- `reference` / `selected`: `n_words`, `total_log10_prob`, `mean_log10_prob_per_word`,
  `perplexity`, and `words[]` with `log10_prob`, `ngram_length` (1 = KenLM backed off to the
  unigram, 2 = matched the bigram), `oov`, and `corpus_count`.
- `decision.length_normalization_flip`: true when the reference has the higher total
  probability but loses on perplexity.
- `changed_word_corpus_counts` and `changed_bigram_corpus_counts`: counts in the stage 02
  corpus. The model saw only a sample of it, so `words[].oov` is the authority on whether the
  model knows a word.
- `candidates`: every candidate in the n-best list, ranked by the model, with the reference
  marked. The list can hold the reference text twice. A duplicate is not a competitor.
- `decision.word_bonus_interval`: the range of β for which `total_log10_prob + β · n_words`
  ranks the reference first. β = 0 is plain total probability, and the ASR literature calls β
  a word insertion bonus. `beta_0_picks_reference` says whether plain total probability would
  already fix the error. `ties` lists same-length candidates with exactly the reference's
  score, which no β can separate. `beating_same_length` lists same-length candidates that are
  strictly more probable.
- `word_bonus_common_interval` (top level): the β range that fixes every feasible error at
  once. `one_beta_fixes_all_feasible: false` means the errors want different βs.

Check that each recomputed `perplexity` matches `reported_perplexity` within 0.1%. The script
prints this as `perplexity_check`. If it does not match, stop: the model or the normalization
is not the one that produced the errors file.

**Tuning trials** (`reports/experiments/<trial>/typical_errors_test.json`): stage 03 discards
each trial's model after scoring it, and `models/experiments/` may hold stale models from an
older run. Pass `--trial reports/experiments/<trial>` instead of `--model`. The script then
retrains that trial's model exactly as `03_tune.py` does (same corpus, same domain-stratified
split with `RANDOM_SEED`, same order) and writes `.cache/typical_errors_evidence_<trial>.json`.
The perplexity check confirms the rebuild. Write the output beside each trial's errors file.
With many trials, apply steps 2–4 with one script that encodes the cause table and the fix
rules, then read a sample of the generated explanations against their evidence before you
report.

### 2. Assign causes

Give each error one or more causes from this list, primary first. Assign a cause only when
the evidence shows it.

| Cause | Evidence that shows it |
| --- | --- |
| `length_normalization` | `length_normalization_flip` is true: the reference is more probable in total and loses only after dividing by a different word count. |
| `oov_in_reference` | A word in the reference's changed span, or one whose cost the extra word dilutes, has `oov: true` and a large negative `log10_prob`. |
| `tokenization_split` | The diff replaces one hyphenated or joined token with its parts (`по-європейськи` → `по європейське`, `з-під` → `з під`). Compare the counts of the joined form and of its parts. |
| `context_backoff` | A changed word scores with `ngram_length` 1: the model has no bigram for it and falls back to the unigram. |
| `cheap_repetition` | The insertion repeats a neighbouring word or adds a frequent function word (`в в`, `відео відео`). Compare the inserted word's `log10_prob` with the reference's `mean_log10_prob_per_word`. |
| `oov_tie` | `word_bonus_interval.ties` is not empty: a misspelling and the reference word are both OOV, so both get the one `<unk>` probability and score exactly the same. Slot order breaks the tie, so the model cannot be right except by luck. |
| `frequent_misspelling` | The selected spelling has higher corpus count or log probability than the reference spelling. |
| `reference_noise` | The reference itself looks wrong (for example an inserted fragment in the reference). Say so instead of blaming the model. |
| `other` | None of the above fits. Describe what you saw. |

### 3. Write the explanation

For each error, write 2–4 plain sentences that a reader without KenLM background can follow:

- State what changed, quoting the words exactly as they appear (Ukrainian stays Ukrainian).
- Give the mechanism with its numbers: total log10 probabilities, word counts, the relevant
  per-word log probabilities, OOV flags, and corpus counts. Every number must appear in the
  evidence file. Round sensibly (two decimals for log probabilities).
- Do not claim what the evidence does not show. If two causes compete, say which one decides
  the outcome and why (for example, "the flip would not happen without the extra word").
- Add a `fix_hint`: one concrete change that would have fixed **this** error, checked against
  `word_bonus_interval`. Say "plain total probability" only when `beta_0_picks_reference` is
  true. Give a word-bonus range only when it is feasible. When `ties` is not empty, no
  scoring rule fixes the error, and the fix is vocabulary: training text that contains the
  word, or a character-level or subword model. Do not promise a gain on the whole test set.

Then write `summary`:

- `primary`: the errors grouped by primary cause. Each group's counts add up to the number of
  errors. If one cause dominates, say how many errors it covers and what that implies about
  the selection rule or the training data.
- `contributing`: every other cause that appears, with its sentence IDs. These groups may
  overlap. This is where the pattern behind a dominant primary cause shows, for example
  cheap repeated words or hyphen splits.
- `fix_coverage`: how many errors plain total probability fixes (`beta_0_picks_reference`),
  whether one word bonus fixes all of them (`word_bonus_common_interval`), and how many have
  OOV ties that no scoring rule can fix.

### 4. Write and validate the file

Schema:

```json
{
  "source": "reports/typical_errors_test.json",
  "model": {"path": "models/speech_kenlm.joblib", "order": 2},
  "selection_rule": "lowest per-word perplexity: 10 ** (-log10 P / n_words)",
  "word_bonus_common_interval": {"beta_min": 2.71, "beta_max": 1.44,
                                 "one_beta_fixes_all_feasible": false},
  "summary": {
    "primary": [
      {"cause": "length_normalization", "sentence_ids": [324, 267], "count": 2,
       "explanation": "..."}
    ],
    "contributing": [
      {"cause": "tokenization_split", "sentence_ids": [324], "count": 1, "explanation": "..."}
    ],
    "fix_coverage": "..."
  },
  "errors": [
    {
      "sentence_id": 324,
      "reference": "...",
      "selected": "...",
      "error_type": "other",
      "diff": [{"op": "replace", "reference": ["..."], "selected": ["...", "..."]}],
      "causes": ["length_normalization", "tokenization_split", "oov_in_reference"],
      "explanation": "...",
      "evidence": {
        "total_log10_prob": {"reference": -22.52, "selected": -24.5},
        "n_words": {"reference": 4, "selected": 5},
        "perplexity": {"reference": 426339.9, "selected": 79378.1},
        "key_words": [{"word": "...", "side": "reference", "log10_prob": -7.1,
                       "oov": true, "ngram_length": 1, "corpus_count": 0}],
        "word_bonus_interval": {"beta_min": null, "beta_max": 1.98, "feasible": true,
                                "beta_0_picks_reference": true, "ties": []}
      },
      "fix_hint": "..."
    }
  ]
}
```

Keep the errors in the order of the input file. Write UTF-8 with `ensure_ascii=False` and an
indent of 2. Then check:

- Every input error appears exactly once, with the same `sentence_id`, `reference`, and
  `selected`.
- Every number in `evidence` matches `.cache/typical_errors_evidence.json`.
- `summary.primary` counts add up to the number of errors, and each error's first cause
  matches its primary group.
- Every cause is from the table in step 2.

## Return

- The path of `typical_errors_explained.json`.
- A short summary of the patterns, with counts, and the single change that would fix the
  most errors.
