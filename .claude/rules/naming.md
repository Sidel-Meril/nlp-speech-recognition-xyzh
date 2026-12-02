# Naming

- Modules, functions, contract columns, and artifact stems use `snake_case`.
- Stage files are `NN_verb.py`, for example `01_get_data.py` and `02_engineer.py`.
- The package name is the model name: `titanic_model`, `hottness_model`.
- Modeling-table columns live in a flat pandera `columns` map with `dtype` and `nullable`. Role names (`key`, `target`, `features`, log columns) live in `config.py`.
- One config name is the key. One is the target. Model inputs are the features list. Log columns stay on the table and are not model inputs.
- Allowed string or code sets use pandera `isin`. A numeric code stays a number.
- Artifacts sit in `data/`, `models/`, and `reports/` under a stem that names the table or model (`raw_passengers.parquet`, `titanic_xgb.joblib`). A scaffolded repo writes `reports/evaluation_train.json` and `reports/evaluation_test.json` from eval, and `reports/plots/loss.png` from training. Each evaluation file has `accuracy`, `roc_auc`, `n_train`, and `n_test`. `accuracy` and `roc_auc` are scored on that split.
- A classifier also writes raw-count plots `reports/plots/confusion_matrix_train.png` and `reports/plots/confusion_matrix_test.png`, and column-normalized plots `reports/plots/confusion_matrix_pred_norm_train.png` and `reports/plots/confusion_matrix_pred_norm_test.png`. Columns are the predicted class. Each normalized column sums to 1.
