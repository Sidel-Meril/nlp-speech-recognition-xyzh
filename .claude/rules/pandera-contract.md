---
paths:
  - "notebooks/pandera-contract.yaml"
---

# Pandera contract

`notebooks/pandera-contract.yaml` is the column contract. Write it so Pandera enforces the integrity checks in `.claude/rules/integrity-checks.md` that are properties of column values. Checks that need row order, grouping, a calendar, or a train/test split stay in the audit notebook.

Read the dataset documentation first, then the table. Bind each role in the integrity-check rule (entity, event time, subject, measure, value, code, label, descriptor) to one column. A role with no column is absent.

## Draft, then edit

Infer a draft and print it. The draft is not the contract. `infer_schema` records the observed dtype and the observed minimum and maximum as `greater_than_or_equal_to` and `less_than_or_equal_to`.

```python
import pandera.pandas as pa

schema = pa.infer_schema(frame)
print(schema.to_yaml())
```

Save the edited YAML as `notebooks/pandera-contract.yaml`. Load and validate the real table with lazy validation so every failing check is reported together:

```python
schema = pa.DataFrameSchema.from_yaml(
    open("notebooks/pandera-contract.yaml").read()
)
validated = schema.validate(frame, lazy=True)
```

`SchemaErrors` means the key rejected rows. Keep a key when those rows are invalid for that integrity check. Leave the key out when the integrity rule says the rows stay visible (a zero that must be inspected, a repeated key that may be a real second event, a gap, a split, or a sample).

Set `coerce: true` so values parse into the declared dtype. Set `strict: true` so an unexpected column fails. Set `ordered: true` so column order matches the YAML.

## Keys the YAML accepts

Column values under `columns` are `Column` arguments. Built-in checks are flat keys on the column, the same shape `to_yaml()` writes. A check with several arguments is a map.

| Key | Meaning |
|---|---|
| `dtype` | Pandas or Pandera dtype (`datetime64[ns]`, `float64`, `int64`, `string[pyarrow]`). |
| `nullable` | `false` rejects nulls. `true` keeps them. Default is `false`. |
| `unique` | `true` rejects duplicate values in that column. |
| `coerce` | Parse the column into `dtype`. |
| `required` | The column must be present. |
| `equal_to` / `not_equal_to` | Every value equals, or does not equal, the scalar. |
| `greater_than` / `greater_than_or_equal_to` | Lower bound. |
| `less_than` / `less_than_or_equal_to` | Upper bound. |
| `in_range` | `min_value`, `max_value`, `include_min`, `include_max`. |
| `isin` / `notin` | Closed set of allowed or forbidden values. |
| `str_matches` | Every value matches a regular expression. |
| `str_contains` / `str_startswith` / `str_endswith` | Substring or edge. |
| `str_length` | `min_value`, `max_value`, or `exact_value`. |
| `unique_values_eq` | The set of distinct values equals the given list. |

On the schema, `unique` is a list of columns that together occur once. Example: `unique: ["Survey ResponseID", "Order date"]`.

## Which integrity check uses which key

Replace an inferred min or max with the bound from the documentation. An observed minimum is not the decision window.

| Integrity check | Write this | When |
|---|---|---|
| Schema & types | `dtype` on every column, schema `strict`, `coerce`, `ordered` | Always. Event time is `datetime64[ns]`. Measure and value are numeric. |
| Missing entity key | `nullable: false` on the entity | The table has an entity. |
| Missing event time | `dtype: datetime64[ns]` and `nullable: false` | The table has an event time. |
| Date range | `greater_than_or_equal_to` and `less_than_or_equal_to`, or `in_range`, on the documented window | The documentation declares a window. |
| Missing subject key | `nullable: false`, or `nullable: true` when gaps are expected | Subject exists. |
| Missing measure | `nullable: false` | Measure exists. |
| Missing value | `nullable: false`, or `nullable: true` when a null amount is legitimate | Value exists. |
| Exact duplicate rows | schema `unique` listing every column | Exact copies are invalid. |
| Entity-time duplicates | schema `unique` of entity and event time | The grain is one row per entity and time. |
| Entity-time-subject duplicates | schema `unique` of those three columns | The grain is one row per entity, time, and subject. |
| Negative measure | `greater_than_or_equal_to: 0` | A count cannot be negative. |
| Zero measure | `not_equal_to: 0` | A zero count is invalid. Omit it when zero must stay visible. |
| Negative value | `greater_than_or_equal_to: 0` | A unit amount cannot be negative. |
| Zero value | `not_equal_to: 0` | A zero amount is invalid. Omit it when zero must stay visible. |
| Unit consistency | numeric `dtype` and `coerce: true` | The value must parse as a number. |
| Code normalization | `isin` of the documented codes | The code has a closed list. Pair with `nullable: true` when a missing code is expected. |
| Label normalization | `isin` of the documented labels, or `str_matches` / `str_length` when the label has a stable pattern | The label is closed or patterned. |

These integrity checks have no column key. Compute them in the notebook: Chronology, Descriptor consistency, Aggregation consistency, Calendar completeness, Distribution changes over time, Duplicates across splits, Roll/lag leakage, Sampling caveat.
