# Basic checks

Run both before finishing a change:

```text
uv run ruff check src tests
uv run pytest
```

- A new or renamed modeling column is added to the role constants in `config.py` when needed and to the stage that produces it in the same change.
- Tests cover behavior: contract rejection, engineered values, a small train run that writes `loss.png`, and an eval run that writes `evaluation_train.json` and `evaluation_test.json`. A classifier eval run also writes `confusion_matrix_train.png`, `confusion_matrix_test.png`, `confusion_matrix_pred_norm_train.png`, and `confusion_matrix_pred_norm_test.png`. Skip tests that only call a private helper.
- A file under `queries/` is the extract. A demo stage may read it and load rows from a library. A warehouse stage executes it. Do not add a second way to fetch the same table.
- Use the DVC remote already named in `.dvc/config`. A demo repo keeps that remote on a local directory.
- `load_model` uses the local joblib when that file is present, and otherwise reads the same path from that DVC remote, cached by md5. An `s3://` URL needs `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.
- `make dvc-push` runs `dvc push` with variables from `.env`.
