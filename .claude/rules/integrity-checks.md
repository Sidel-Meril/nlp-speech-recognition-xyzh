---
paths:
  - "src/**/data_contract.yaml"
  - "notebooks/pandera-contract.yaml"
  - "notebooks/data-quality-audit.ipynb"
---

# NLP Data Quality Rules

These rules apply to NLP datasets generally. When the target artifact is a KenLM n-gram language model corpus, the additional KenLM-specific requirements in Sections 3.1 and 5.9 MUST also be applied.

## 1. Normative language

The key words "MUST", "MUST NOT", "REQUIRED", "SHALL", "SHALL NOT", "SHOULD", "SHOULD NOT", "RECOMMENDED", "NOT RECOMMENDED", "MAY", and "OPTIONAL" are to be interpreted as described in BCP 14 [RFC 2119] [RFC 8174] when, and only when, they appear in all capitals.

- `MUST` / `REQUIRED`: an absolute requirement.
- `MUST NOT`: an absolute prohibition.
- `SHOULD` / `RECOMMENDED`: a recommendation that can be disregarded only for a valid reason, with the consequences understood and documented.
- `SHOULD NOT` / `NOT RECOMMENDED`: discouraged practice that can be used only when justified and documented.
- `MAY` / `OPTIONAL`: a permitted choice.

Use these keywords deliberately. Do not use lowercase forms as hidden normative requirements. Do not make every preference a `MUST`.

## 2. Agent behavior

When this rule applies, the Agent MUST:

1. Inspect the repository, current data contract, dataset schema, configuration, existing validation code, and tests before proposing or implementing changes.
2. Follow existing project architecture, naming, logging, typing, and test conventions unless they conflict with a requirement in this rule.
3. Reuse existing dependencies and utilities where practical. Do not add a new data-quality framework, distributed engine, or NLP dependency unless the task requires it and the reason is explained.
4. Implement checks as executable validations over the actual dataset. A check that only declares a rule, prints a message, or checks that a configuration entry exists MUST NOT be reported as completed.
5. Add or update tests for new or changed checks, including boundary cases and missing/nullable fields.
6. Report which checks were implemented and run, the test results, and any checks that remain unimplemented or unexecuted. The Agent MUST NOT claim that validation passed when it was not run.

The Agent MUST NOT invent dataset columns, label taxonomies, accepted languages, time windows, similarity thresholds, text-length limits, class-balance thresholds, or privacy rules. It MUST read these from the project contract/configuration. When a required value is absent, it MUST identify the gap and either request the missing decision or add an explicit configurable default with a documented rationale. It MUST NOT silently present a guessed value as a project requirement.

## 3. Scope and data contract

Apply checks according to the NLP task and the project data contract. Before validating data, identify and map applicable logical roles to actual columns:

| Logical role | Meaning | Applicability |
|---|---|---|
| `document_id` | Stable identifier for a document, sample, or record. | Required when record-level traceability, joins, or deduplication need it. |
| `text` | Raw or processed text supplied to an NLP task. | Required for text-based tasks. |
| `language` | Declared language or language variety. | Required when the task or contract requires language-specific handling. |
| `label` | Supervised target or category. | Required for the relevant supervised subset. |
| `annotation` | Structured label, span, entity, relation, or other annotation. | Required for annotation-based tasks. |
| `annotator_id` | Identity or pseudonymous identifier of an annotator. | Required for annotator-level quality analysis. |
| `source` | Origin of a record. | Required when provenance or source controls apply. |
| `timestamp` | Collection, publication, or event time. | Required only for temporal use cases. |
| `domain` | Subject-matter or application domain. | Required when domain-level analysis or constraints apply. |
| `metadata` | Additional contract-defined attributes. | Defined by the project. |
| `split` | Train, validation, test, or other partition. | Required for split-based model development/evaluation. |
| `tokens` | Tokenized representation. | Required when tokenization is part of the pipeline. |
| `features` | Derived model inputs or features. | Required when feature generation is part of the pipeline. |
| `sentence_id` | Stable identifier for an extracted sentence. | Required when sentence-level traceability, rejection auditing, or deduplication is needed. |
| `normalized_text` | Text after the declared Unicode and text-normalization steps. | Required when normalization is part of the pipeline; raw text MUST remain available. |
| `token_count` | Number of tokens in the final sentence representation. | Required when tokenization or sentence-length validation is part of the pipeline. |
| `character_count` | Character count under a declared counting convention. | Recommended for text-quality analysis and configured length checks. |
| `normalization_form` | Unicode normalization form, such as NFC or NFKC. | Required when normalization consistency must be auditable. |
| `tokenizer` | Tokenizer identity, version, and relevant configuration. | Recommended for reproducibility; required when the contract mandates a specific tokenizer. |


### 3.1 KenLM n-gram corpus logical roles

When the project trains a KenLM n-gram language model, the Agent MUST map the
project's actual columns to the following corpus roles. These are logical roles,
not a demand to create columns with these exact names. The project data contract
remains authoritative.

| Logical role | Meaning | Applicability |
|---|---|---|
| `document_id` | Stable identifier of the source document. | Required when document-level traceability, deduplication, grouping, or split-leakage prevention is needed. |
| `sentence_id` | Stable identifier of an extracted sentence. | Required when sentence-level traceability, rejection auditing, or sentence-level deduplication is needed. |
| `text` | Original sentence or source text before normalization/tokenization. | Required for text-based corpus preparation; MUST be preserved or reproducibly accessible. |
| `normalized_text` | Sentence after the declared Unicode normalization and text-cleaning policy. | Required when preprocessing creates a normalized representation. |
| `tokens` | Ordered token sequence for a sentence. | Required when tokenization is an explicit pipeline stage; this sequence is serialized as whitespace-separated tokens for KenLM input. |
| `language` | Language or language variety assigned to the sentence. | Required for language-specific models, multilingual partitioning, or language controls. |
| `source` | Origin of the text. | Required when provenance, licensing, or source-quality controls apply. |
| `domain` | Subject-matter domain. | Required when controlling domain composition or building domain-specific models. |
| `timestamp` | Collection, publication, or event time. | Required for temporal corpus analysis, freshness constraints, or chronological evaluation. |
| `split` | Train, validation, test, or other corpus partition. | Required when held-out evaluation or split-based development is used. |
| `token_count` | Number of tokens in the final token sequence. | Required for sentence-length checks and corpus statistics. |
| `character_count` | Character count under a declared convention. | Recommended for text-quality analysis and configured length checks. |
| `normalization_form` | Unicode normalization form used, such as NFC. | Required when normalization consistency must be auditable. |
| `tokenizer` | Tokenizer name, version, and configuration. | Recommended for reproducibility; required when the project mandates a tokenizer. |
| `metadata` | Additional contract-defined corpus attributes. | Optional; defined by the project. |

The Agent MUST NOT require supervised fields such as `label`, `annotation`, or
`annotator_id` for ordinary KenLM language-model training unless the project
explicitly uses them for a separate task or corpus-selection policy.

For every applicable role, the contract MUST define required/optional/nullable
status, type, format, allowed values, and constraints. The Agent MUST NOT invent
column names or thresholds. If the corpus is stored in a different schema, the
Agent MUST document the mapping to these logical roles.

For every role, the contract MUST state whether it is required, optional, or nullable, and define applicable types, formats, allowed values, and constraints.

A role MUST be validated only when it is applicable under the contract. If a role is absent from the contract, the audit MUST still emit the corresponding check with `n_fail = 0` and a `detail` stating that the role is absent or not applicable. An optional or nullable field MUST NOT be treated as invalid solely because it is null.

The raw source text MUST be preserved or remain reproducibly accessible. Normalized text, tokenized text, and derived features MUST be stored separately from the raw value unless the existing architecture explicitly guarantees immutable source retention.

## 4. Required audit order

The audit MUST follow this order. A later stage MUST NOT hide, overwrite, or erase a failure from an earlier stage.

1. **Schema and types:** required columns, column types, structural format, and contract conformance.
2. **Missingness:** null, empty, whitespace-only, and sentinel values, evaluated separately.
3. **Identifiers and metadata:** required IDs, formats, uniqueness constraints, and metadata validity.
4. **Duplicates:** exact duplicate records, exact duplicate text, then near-duplicate text or records.
5. **Text integrity:** Unicode validity, encoding corruption/mojibake, malformed extraction, and unexpected control characters.
6. **Language:** declared versus detected language, accepted language set, and language distribution.
7. **Text characteristics:** character count, word/token count, text format, repetition, vocabulary/diversity metrics, and outliers.
8. **Labels and annotations:** taxonomy membership, annotation schema, span boundaries, label consistency, and annotator agreement when applicable.
9. **Distributions and coverage:** class, language, source, domain, topic, and other contract-defined distributions.
10. **Cross-field consistency:** text-label, source-domain, metadata-text, and other task-specific relationships.
11. **Aggregation and counts:** raw row counts and grouped counts/statistics must reconcile.
12. **Temporal validity:** timestamp parsing, declared time windows, chronology, and gaps, when applicable. Parse timestamps before any check that uses them.
13. **Split integrity and leakage:** exact/near-duplicate leakage, group leakage, split assignment, and distribution comparisons.
14. **Tokenization and preprocessing:** tokenizer outputs, sequence lengths, transformation consistency, and train/evaluation leakage.
15. **Corpus statistics (when applicable):** sentence/token totals, vocabulary size, sentence-length distribution, duplicate rates, and configured n-gram count/frequency diagnostics.
16. **Privacy and provenance:** sensitive information, permitted sources, licensing/usage constraints, and dataset documentation.

Checks for non-applicable stages MUST still be represented in the audit output when the project requires a fixed check list. The detail MUST state why they are not applicable.

## 5. NLP validation requirements

### 5.1 Schema, completeness, and identifiers

- Required columns MUST exist and conform to the declared schema and types. A missing required column or contract-level schema violation is **Critical**.
- Required input text MUST be present and non-empty after the contract-defined whitespace check. Missing or unusable required model input is **Critical** for the affected pipeline.
- Required target labels MUST be present for supervised training/evaluation rows. Missing required targets are **Critical** for that supervised pipeline; unlabeled records MAY be retained in a separately declared unsupervised, pretraining, or inference dataset.
- Required identifiers MUST be present and conform to their declared format. Missing identifiers are at least **High**; classify as **Critical** only when the contract makes traceability or correct record association a blocking invariant.
- Null, empty string, whitespace-only string, and declared sentinel values MUST be counted separately where they have different meanings.

### 5.2 Duplicates and leakage

- Exact duplicate rows and exact duplicate text MUST be measured and reported.
- Near-duplicate detection MUST declare the comparison unit (document, paragraph, sentence, or sample), normalization, algorithm/metric, threshold, and scope.
- Duplicate detection MUST NOT delete data automatically unless the project explicitly authorizes a deduplication policy. Repeated text can be valid in conversations, paraphrase datasets, preference pairs, multi-label data, or repeated-event corpora.
- Exact duplicates across train/evaluation splits MUST be treated as **Critical** leakage when split independence is required.
- Near-duplicate matches across splits MUST be reported for review. Confirmed leakage is **Critical** when split independence is required; similarity alone MUST NOT be treated as proof of leakage.
- Related records (for example, documents from the same user, conversation, source document, or entity) MUST remain in one split when the evaluation design requires group independence.

### 5.3 Text and language integrity

- Text validation MUST detect relevant malformed or corrupted content, including encoding artifacts and unexpected replacement characters.
- Text normalization MUST be task-specific. The Agent MUST NOT remove punctuation, casing, diacritics, whitespace structure, markup, emojis, special tokens, or other linguistic content unless the task contract authorizes the transformation.
- The original text MUST remain available for audit and reproducibility.
- Language detection MUST use an explicit accepted-language set and, where supported, a configured confidence threshold. Language detection results MUST be treated as estimates, not infallible ground truth.
- Multilingual text, code-switching, transliteration, short samples, and language varieties MUST be handled according to the task contract. They MUST NOT be flagged as invalid merely because a single-language detector disagrees.
- Text-length limits, repetition thresholds, and format rules MUST be task/model-specific and configurable. The Agent MUST NOT invent universal minimum or maximum text lengths.

### 5.4 Labels and annotations

- Every required label MUST belong to the contract-defined taxonomy. An invalid target label is **Critical** for the affected supervised task.
- Label normalization MAY standardize only declared aliases, casing, or whitespace variants. It MUST NOT merge semantically distinct classes without an approved mapping.
- Annotation records MUST conform to the declared schema. NER/entity spans MUST use the declared offset convention and align with the source text after the documented normalization policy.
- Conflicting annotations MUST be counted and reviewed. A disagreement MUST NOT automatically be resolved by selecting an arbitrary label.
- Inter-annotator agreement MUST be measured only when multiple annotations exist and MUST use a metric suitable for the annotation task and data type. The acceptance threshold MUST come from project guidance or explicit configuration; there is no universal threshold.
- Human review or an LLM-as-a-judge MAY be used for semantic/text-label checks. The method, sample coverage, rubric, and threshold MUST be documented. Model-generated judgments MUST NOT be presented as verified ground truth without an approved review process.

### 5.5 Distribution, representativeness, and drift

- The audit SHOULD report counts and proportions for labels, languages, sources, domains, topics, and splits when those fields exist.
- Class imbalance MUST be measured, but MUST NOT be treated as an automatic failure. A warning threshold MUST be task-specific and configured.
- Distribution shifts MUST be compared with a named baseline or prior dataset version when available. The baseline, metric, time window, and threshold MUST be recorded.
- Dataset absence or sampling MUST NOT be interpreted as a measured zero or as proof that a language, class, topic, or population is absent from the real world.
- Representativeness claims MUST be supported by documented sampling and population assumptions.

### 5.6 Aggregation, temporal checks, and splits

- Raw record counts MUST reconcile with grouped counts. Any unexplained row loss or duplication during transformation is **Critical**.
- Timestamp parsing MUST happen before temporal checks. Invalid timestamps MUST be counted separately from valid timestamps outside the declared time window.
- Chronological splitting MUST be used when required by the use case. Training data MUST NOT contain records later than the declared cutoff when the contract defines a forward-in-time evaluation.
- Preprocessing components that learn from data (for example, vocabularies, scalers, feature selectors, imputation rules, or corpus-derived statistics) MUST be fitted on training data only when required by the evaluation design. Applying a transformation fitted on validation/test data is **Critical** leakage.
- Train, validation, test, and production/inference data MUST use consistent transformation logic, while preserving the rule that learned transformations are fitted only on the permitted training/reference data.

### 5.7 Tokenization and model-input checks

- Tokenization MUST use the declared tokenizer, version, configuration, and special-token policy.
- The audit MUST detect unexpected empty token sequences, malformed token IDs, invalid special-token placement, and sequences outside configured model limits.
- Truncation and padding MUST follow explicit task/model configuration. The Agent MUST NOT assume one universal maximum sequence length.
- For instruction/chat datasets, message roles, turn order, tool-call structure, and required prompt/response fields MUST conform to the declared conversation schema.
- For task-specific datasets, activate additional checks only when relevant: NER span/entity validity; translation source-target language-pair validity; question-answer/context consistency; summarization source-summary consistency; semantic-pair completeness and score range; or prompt-completion structure.


### 5.9 KenLM n-gram language-model corpus requirements

Apply this subsection only when the target training artifact is a KenLM n-gram
language-model corpus. These requirements supplement, and do not replace, the
general NLP requirements above.

#### Corpus serialization and sentence boundaries

- The final KenLM text corpus MUST be valid UTF-8 unless the project explicitly
  documents and verifies another supported encoding.
- The serialized corpus MUST use one sentence per line, with tokens separated
  by whitespace, unless the selected KenLM input workflow explicitly specifies
  another format.
- The Agent MUST verify that line boundaries correspond to the intended
  sentence segmentation. It MUST NOT silently concatenate sentences or split
  sentences differently between training and evaluation.
- Sentence-boundary markers and unknown-token symbols MUST follow the selected
  KenLM workflow. The Agent MUST NOT manually inject boundary markers or
  special symbols unless the project configuration explicitly requires them.
- The final serialized training file MUST be checked for empty lines, malformed
  encoding, unexpected control characters, and tokens containing unintended
  whitespace.
- The Agent MUST record the exact preprocessing and serialization command or
  code path used to produce the KenLM input file.

#### Text normalization and tokenization

- Unicode normalization MUST follow an explicit project policy. NFC is a
  reasonable default when the project has not selected a different form, but
  the Agent MUST document the choice rather than silently applying it.
- Case folding, lowercasing, accent/diacritic removal, punctuation removal,
  number normalization, transliteration, markup removal, and emoji handling
  MUST be controlled by explicit configuration or the data contract.
- The raw source text MUST remain available. Normalized text and tokenized
  output MUST be stored as derived representations or be reproducibly
  regenerable.
- Training, validation, test, and inference text MUST use compatible
  normalization, sentence segmentation, and tokenization logic.
- The tokenizer identity, version, language settings, and configuration SHOULD
  be recorded. If the tokenizer is fixed by contract, a mismatch is Critical.
- Language-specific segmentation MUST be used where the language requires it.
  A whitespace tokenizer MUST NOT be assumed to recover linguistic word
  boundaries for every writing system.
- Token counts MUST be computed from the exact token sequence serialized to
  the KenLM corpus, not from a different intermediate representation.

#### Sentence and corpus quality

- Empty and whitespace-only sentences MUST be counted and excluded from the
  serialized training corpus unless the project explicitly defines a reason
  to retain them.
- Replacement characters, decoding artifacts, and unexpected control
  characters MUST be detected. Confirmed corruption in model input is at
  least High; widespread corruption that invalidates the corpus is Critical.
- Sentence-length limits, character limits, repetition thresholds, accepted
  languages, and source/domain proportions MUST come from project
  configuration or an approved data contract. The Agent MUST NOT invent
  universal thresholds.
- Exact duplicate sentences and documents MUST be measured. Near-duplicate
  detection MUST declare its unit, normalization, method, threshold, and scope.
- Duplicate text MUST NOT be removed automatically merely because it repeats.
  Repetition can represent the target language distribution and affects
  n-gram counts. Deduplication MUST follow an explicit corpus policy, with
  before/after counts recorded.
- When evaluation independence is required, document/group leakage and exact
  duplicate leakage across train/evaluation partitions MUST be checked.
  Sentence-level deduplication alone MUST NOT be treated as sufficient when
  multiple sentences originate from the same document.
- The Agent SHOULD report sentence count, token count, vocabulary size,
  average/median/minimum/maximum sentence length, and duplicate rates.
  Additional metrics MAY include type-token ratio, singleton/doubleton
  statistics, and n-gram count-of-counts.

#### N-gram and model-specific diagnostics

- The configured n-gram order and KenLM estimation options MUST be recorded.
  The Agent MUST NOT assume a universal n-gram order or smoothing setting.
- When n-gram statistics are computed, the report MUST state the n-gram order,
  counting method, corpus partition, and whether counts are raw or filtered.
- Count-of-counts and rare n-gram statistics SHOULD be inspected when using
  smoothing methods that depend on them. They are diagnostics, not universal
  pass/fail thresholds.
- Vocabulary coverage and out-of-vocabulary rate SHOULD be measured on the
  declared evaluation corpus using the same tokenization policy. The
  evaluation denominator and unknown-token handling MUST be documented.
- Perplexity MUST be computed only on a clearly identified held-out corpus,
  with the model, tokenization, sentence-boundary treatment, and scoring
  conventions recorded. Training-corpus perplexity MUST NOT be presented as
  held-out generalization performance.
- Corpus-level distribution metrics MUST be interpreted against a named
  baseline or the intended deployment domain. Rare words, names, technical
  terms, and low-frequency n-grams MUST NOT be discarded solely for being
  infrequent.

#### KenLM acceptance artifact

Before training, the Agent SHOULD produce or update a corpus manifest containing
the source/version, split, language/domain scope, encoding, normalization form,
sentence segmentation method, tokenizer/version/configuration, special-symbol
policy, line and token counts, deduplication policy, and the exact training
command/configuration.

The Agent MUST distinguish:
1. source records/documents;
2. extracted sentences;
3. accepted sentences;
4. rejected/quarantined sentences; and
5. serialized KenLM input lines.

Any unexplained loss or multiplication of records between these stages is
Critical. Rejected records SHOULD retain stable identifiers and machine-readable
rejection reasons without exposing sensitive raw text in logs.

### 5.8 Privacy and provenance

- Sensitive-data checks MUST follow the project's privacy, security, retention, and access-control requirements.
- Records that violate an applicable legal, contractual, or project restriction MUST be quarantined or blocked from unauthorized processing. Treat a confirmed policy violation as **Critical**.
- PII scans that run on a sample MUST report their sampling method and coverage. A sampled scan MUST NOT be described as exhaustive.
- Logs and audit examples MUST NOT expose raw sensitive text. Use redacted examples or record identifiers where possible.
- Dataset source, collection method, license/usage restrictions, preprocessing history, and known limitations MUST be recorded when applicable.

## 6. Severity model

Each check MUST have a documented severity. The Agent MUST NOT lower a severity simply to make the gate pass.

- **Critical:** A violation that invalidates the contract, required model input/target, split independence, preprocessing independence, or an applicable privacy/security requirement. Critical failures block the affected downstream activity.
- **High:** A material quality issue requiring investigation or correction, but not necessarily blocking the entire dataset by itself.
- **Medium:** A quality concern, distribution anomaly, or outlier requiring review and documentation.
- **Informational:** A limitation, sampling caveat, or observation that affects interpretation but is not itself a failed validation.

Thresholds MUST be explicit in configuration or in the data contract. The Agent MUST NOT infer thresholds from a small sample and silently promote them to project-wide policy.

A documented exception MUST include the check, affected data/scope, rationale, approving owner, impact, and expiry/review condition. An exception MUST NOT silently rewrite the original check result or hide the failure.

## 7. Standard audit result and status gate

The audit MUST emit exactly one result per defined check, in the declared order. Each result MUST contain:

| Field | Requirement |
|---|---|
| `check` | Stable check name or ID. |
| `severity` | `Critical`, `High`, `Medium`, or `Informational`. |
| `status` | `PASS`, `FAIL`, `WARN`, or `INFO`. |
| `detail` | Computed result, method, threshold, denominator, and explanation as applicable. |
| `n_fail` | Non-negative integer count of failed records, groups, or dataset-level constraints. |

`n_fail` MUST be defined consistently for each check. For record checks, it is the number of affected records; for group checks, the number of affected groups; for dataset-level checks, the number of failed constraints. `detail` SHOULD include the denominator and rate where meaningful.

Status assignment MUST follow these rules:

- Critical and `n_fail > 0` => `FAIL`.
- High or Medium and `n_fail > 0` => `WARN`.
- `n_fail == 0` => `PASS`, except an informational-only result, which MUST be `INFO`.
- A role absent from the contract => `PASS`, `n_fail = 0`, with `detail` explicitly stating that the role is absent/not applicable.

For KenLM corpus audits, the fixed check list SHOULD additionally include checks for serialized line format, sentence/token count reconciliation, token whitespace validity, preprocessing consistency, duplicate/leakage policy, and applicable corpus-statistics diagnostics. Non-applicable diagnostics MUST be reported as `INFO` or as a documented not-applicable `PASS`, consistently with the project audit schema.

The closing gate MUST raise an exception if any required check is absent or any Critical check is `FAIL`. High and Medium findings MUST remain visible in the output. The exact message `integrity checks passed` MUST be printed only when all required checks have run and no Critical check has failed.

## 8. Implementation and testing requirements

- Checks MUST operate on the actual dataset or on a clearly identified, documented sample. Sampling MUST be explicit; sample-only findings MUST NOT be represented as full-dataset counts.
- Checks SHOULD be deterministic and reproducible. Record the relevant configuration, tokenizer/model versions, random seed, and sampling parameters when applicable.
- The implementation MUST avoid mutating the raw input dataset. Cleaning, quarantine, and normalization MUST produce explicit derived outputs or transformations.
- The implementation SHOULD use the repository's existing dataframe stack (for example, pandas, Polars, or Spark if already present). Do not introduce a distributed engine as a requirement for ordinary validation.
- Each check MUST have tests for passing data, failing data, empty datasets, nulls, nullable/absent roles, and relevant boundary conditions.
- Tests MUST verify both `n_fail` and the assigned status/severity behavior.
- The final gate MUST be tested for missing checks, Critical failures, High/Medium warnings, and the all-pass case.
- The audit MUST preserve enough evidence to reproduce and investigate failures without unnecessarily storing sensitive text.

## 9. Required completion response from the Agent

After implementing or changing NLP data quality checks, the Agent MUST summarize:

1. Files and checks changed.
2. Contract/configuration assumptions used and any unresolved decisions.
3. Tests and validation commands actually executed, with their results.
4. Critical failures, High/Medium warnings, and checks not run.
5. Whether the acceptance gate passed.

The Agent MUST NOT state `integrity checks passed` unless the implemented gate actually ran and satisfied Section 7.

## 10. Authoritative references

Use these sources as implementation guidance. The project data contract remains authoritative for project-specific requirements and thresholds.

- BCP 14 — [RFC 2119: Key words for use in RFCs to Indicate Requirement Levels](https://www.rfc-editor.org/rfc/rfc2119).
- BCP 14 — [RFC 8174: Ambiguity of Uppercase vs Lowercase in RFC 2119 Key Words](https://www.rfc-editor.org/rfc/rfc8174).
- Claude Code — [Memory and `.claude/rules`](https://docs.claude.com/en/docs/claude-code/memory).
- AWS — [Amazon SageMaker AI: Data quality evaluation](https://docs.aws.amazon.com/sagemaker/latest/dg/ai-data-preparation-dq.html). Relevant coverage includes text quality and filtering, language detection, label balance, PII detection, exact/fuzzy deduplication, row-level rules, and dataset-level metrics.
- AWS Machine Learning Blog — [An introduction to preparing your own dataset for LLM training](https://aws.amazon.com/blogs/machine-learning/an-introduction-to-preparing-your-own-dataset-for-llm-training/). Relevant coverage includes text filtering, language and length filters, repetitive content, deduplication, task-specific labeling, and human review.
- AWS Glue — [Data Quality Definition Language rule type reference](https://docs.aws.amazon.com/glue/latest/dg/dqdl-rule-types.html). Relevant coverage includes completeness, uniqueness, schema and data types, value constraints, column lengths, and statistical checks.
