.PHONY: help install get-train-corpus engineer tune train eval llm-eval all lint fmt test dvc-repro dvc-push

# UberText KenLM rescoring DAG. Stage 01 downloads UberText JSONL
# for training only. Validation is data/ua_asr_hypotheses_500.jsonl.
# Artifact paths live in dvc.yaml. Make targets pass the same CLI args.
# The DVC remote is the local folder dvc-remote/, not a bucket.
# dvc-push reads .env so an s3:// remote can see AWS keys.
#
#   01_get_data  UberText text_only exports -> data/raw_ubertext.jsonl, data/corpus_metadata.json
#   02_engineer          normalize pipeline + n-best -> data/sentences.jsonl, models/speech_preprocessor.joblib,
#                        data/ua_asr_test.jsonl (ASR n-best normalized once for tuning)
#   03_tune              Optuna grid: ngram {1,2,3} x sentences {1K..100K}, train + score the ASR table only
#                        -> reports/best_params.json, reports/speech_kenlm.db, tuning plots,
#                        reports/experiments/<trial>/ (trial card + eval plots)
#   04_train             KenLM at best params on UberText -> models/speech_kenlm.joblib, models/kenlm/,
#                        reports/training_card.json
#   05_eval              score ua_asr_hypotheses_500.jsonl -> evaluation_test.json, typical_errors_test.json,
#                        samples_test.jsonl, reports/plots/*_test.png (plots.py)
#   06_llm_eval          (not in dvc.yaml) Qwen3.5-4B GGUF rescoring vs. KenLM -> llm_evaluation_test.json,
#                        llm_samples_test.jsonl, llm_comparison_test.json, reports/plots/kenlm_vs_llm_test.png

help:
	@echo "Targets: install get-train-corpus engineer tune train eval llm-eval all test lint dvc-repro dvc-push"

install:
	uv sync --extra train

# Stage 06 is not in dvc.yaml. Run after eval.
llm-eval:
	uv run --extra train --extra qwen python src/speech_recognition_model/06_llm_eval.py \
	  --test data/ua_asr_hypotheses_500.jsonl \
	  --kenlm-metrics reports/evaluation_test.json \
	  --kenlm-samples reports/samples_test.jsonl \
	  --kenlm-dir models/kenlm \
	  --llm-metrics reports/llm_evaluation_test.json \
	  --llm-samples reports/llm_samples_test.jsonl \
	  --comparison reports/llm_comparison_test.json \
	  --plots reports/plots

dvc-repro:
	uv run dvc repro

lint:
	uv run ruff check src tests

fmt:
	uv run ruff format src tests

test:
	uv run --extra train pytest
