---
name: data-quality-audit
description: >-
  Builds notebooks/pandera-contract.yaml, an executed
  notebooks/data-quality-audit.ipynb, and notebooks/data-quality-audit.pdf
  from a data file and an optional knowledge base. Use when the user supplies
  a table, asks for a data-quality audit, or asks for the Pandera contract
  plus notebooks/data-quality-audit.ipynb.
---

# Data-quality audit

Inputs are a data file and an optional knowledge base (notes, a paper, a repository, or a catalog). If no knowledge base is given, inspect the table and search for an opensource explanation. The dataset's own documentation outranks the sample and outranks a third-party notebook.

Copy the templates, replace every `__TOKEN__`, then improve the contract and the notebook until all three outputs exist. Do not invent a citation.

## Templates

- `.claude/templates/pandera_contract.yaml.template` → `notebooks/pandera-contract.yaml`
- `.claude/templates/data-quality-audit.ipynb.template` → `notebooks/data-quality-audit.ipynb`

| Token | Replace with |
| --- | --- |
| `__DATASET__` | Human name of the table. Not the filename. |
| `__DATA_PATH__` | Path under `data/`, such as `data/table.parquet`. |
| `__ENTITY__` `__EVENT__` `__SUBJECT__` `__MEASURE__` `__VALUE__` `__CODE__` `__LABEL__` `__DESCRIPTOR__` | Contract column for that role, or `None` when the role is absent. |
| `__WINDOW_START__` `__WINDOW_END__` `__TRAIN_END__` | `pd.Timestamp(...)` from the documentation, or `None`. |
| `__SEASON_PERIOD__` `__ROLLING__` | Integers for the declared cycle and the lag window, or `None`. |
| `__UNITS_MEASURE__` `__UNITS_VALUE__` | Unit names used on axes. |

## Workflow

1. Put the data file under `data/` if it is not already there. Do not download it again.
2. Read the knowledge base. If none was given, profile the columns and search for an opensource explanation (documentation, paper, repository, catalog). Write what you found in the notebook introduction.
3. Copy both templates and replace the tokens. Bind each role to one column. A role with no column stays absent.
4. Draft the contract with `pandera.pandas.infer_schema`, then edit that draft into `notebooks/pandera-contract.yaml` using `.claude/rules/pandera-contract.md`. An observed minimum is not the decision window. After each added check, `DataFrameSchema.from_yaml(...).validate(frame, lazy=True)`. Keep a key that rejects rows the integrity rule calls invalid. Leave the key out when those rows must stay visible. Stop adding column checks at the first such refusal. Chronology, gaps, splits, leakage, and the sampling caveat stay in the notebook.
5. Fill the notebook one integrity-check stage at a time. Explain every check from `.claude/rules/integrity-checks.md` in markdown, including the count. A check whose role is absent has `n_fail` 0 and a detail that says the role is absent.
6. Draw every plot from `.claude/rules/integrity-plots.md` whose roles exist. Each figure is one PNG at 300 dpi under `.cache/figure-review`. Do not write a PDF or SVG of the figure. Skip a plot whose role is absent, name the missing role, and do not invent a column. Use the event-time grain of the contract. Do not shade weekends that do not exist. Gaps stay missing. STL and ACF may interpolate only for that figure, and the title must say so.
7. The notebook must satisfy `.claude/rules/notebook.md`. The first code cell runs `%matplotlib inline` and is tagged `remove_cell`. Helper bodies stay in that cell. Each chart call stays untagged and passes the plotted columns. Each chart is followed by a markdown interpretation. The last cell is tagged `hide-input` and displays the integrity summary as a table with columns `check`, `severity`, `status`, `detail`, and `n_fail`, in rule order. Critical and `n_fail > 0` is `FAIL`. High or Medium and `n_fail > 0` is `WARN`. `n_fail == 0` is `PASS`, except Sampling caveat, which is `INFO`. That cell raises when a required check is missing or a Critical check is `FAIL`. Otherwise it prints `integrity checks passed`. Every required plot stays in the report. Do not drop one to chase the six-page budget.
8. Execute the notebook. This writes the PNGs and the integrity table. Do not start the PDF conversion in this step. `TagRemovePreprocessor` runs before execute, so a combined execute-and-pdf command would also drop the helper cells before they run.

```bash
uv run jupyter nbconvert notebooks/data-quality-audit.ipynb \
  --to notebook --execute --inplace --ExecutePreprocessor.timeout=600
```

`integrity checks passed` means the check table is complete and no Critical check is `FAIL`. The letter check only confirms that the expected PNG names exist. Neither one opens a figure.
9. Before any PDF is written, open every PNG in `.cache/figure-review` and review it against `.claude/rules/figure-editorial.md`. Read the image file the notebook wrote, at its publication size. For each figure, mark every applicable requirement ID pass or fail, and mark inapplicable IDs N/A. A filename, a dpi value, or a glance at the caption is not this review. Reject a figure when an applicable requirement fails, including an axis that hides a series, a band or grid that covers the data, an annotation that crosses the observations, a legend word that does not match the mark, or a title that claims more than the drawn points show. `.claude/examples/wrong-plot.py` is a rejection example. `.claude/examples/good-plot.py` is the reference for the original bar chart, still subject to the expanded requirements.
10. If any PNG fails, fix the plotting code, run the execute command again, and review every affected PNG again. Leave the PDF unwritten until every applicable requirement passes.
11. Render the PDF only after step 9 passes for every PNG from this execution:

```bash
uv run jupyter nbconvert notebooks/data-quality-audit.ipynb \
  --to pdf --output-dir notebooks --output data-quality-audit \
  --TagRemovePreprocessor.enabled=True \
  --TagRemovePreprocessor.remove_input_tags=hide-input \
  --TagRemovePreprocessor.remove_all_outputs_tags=remove_output \
  --TagRemovePreprocessor.remove_cell_tags=remove_cell
```

## Return

- `notebooks/pandera-contract.yaml`
- `notebooks/data-quality-audit.ipynb` with execution outputs
- `notebooks/data-quality-audit.pdf`
