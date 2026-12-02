# Layout

```text
src/<package>/NN_<step>.py
src/<package>/data_contract.yaml
src/<package>/model.py
src/<package>/queries/
notebooks/
dvc.yaml
tests/
data/  models/  reports/  reports/plots/
```

- The numeric prefix is pipeline order. `dvc.yaml` has one stage per script, in that order.
- `data_contract.yaml` is the raw-column pandera schema. There is no `data_contract.py` wrapper. Artifact paths live in `dvc.yaml` (and Make targets that mirror those CLI args). Contract YAML paths stay beside the package in `config.py`. `model.py` loads the saved joblib for callers outside the DAG.
- A stage reads the previous artifact and writes its own. Notebooks call those functions.
- A helper used by one stage stays in that stage file. Add another module only for a client several stages share, such as a warehouse connection.
- Add a stage with the next number, a `dvc.yaml` stage, and a Make target. Keep a single package under `src/`.
- Match stage names already in the repo. Use this skeleton when adding a pipeline or starting a repo.
- A scaffolded model repo provides the same report artifacts. The train stage writes `reports/plots/loss.png`. The eval stage writes `reports/evaluation_train.json` and `reports/evaluation_test.json`.
- A classifier eval stage also writes `reports/plots/confusion_matrix_train.png`, `reports/plots/confusion_matrix_test.png`, `reports/plots/confusion_matrix_pred_norm_train.png`, and `reports/plots/confusion_matrix_pred_norm_test.png`.
