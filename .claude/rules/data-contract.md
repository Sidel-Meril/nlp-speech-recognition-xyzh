---
paths:
  - "src/**/data_contract.yaml"
---

# Data contract

The key words MUST, MUST NOT, SHOULD, and MAY are used as in RFC 2119.

`src/<package>/data_contract.yaml` is the raw-column pandera schema. There is no `data_contract.py` wrapper.

- The YAML MUST be a pandera dataframe schema document loadable with `from pandera.io.pandas_io import from_yaml`.
- The YAML MUST set `schema_type: dataframe`, `api: pandas`, `coerce: true`, `strict: true`, and `ordered: true`.
- The YAML MUST contain a flat `columns` map. It MUST NOT use `key`, `target`, `features`, `log`, `role`, `sources`, `transform`, `values`, or a custom `checks` list.
- Every column MUST have `dtype` and `nullable`. `dtype` MUST be a pandera/pandas dtype string such as `int64`, `float64`, or `str`.
- A column MAY set pandera built-in check keys or schema properties as sibling keys on the column, including `greater_than`, `greater_than_or_equal_to`, `less_than`, `less_than_or_equal_to`, `equal_to`, `not_equal_to`, `in_range`, `isin`, `notin`, `str_matches`, `str_contains`, `str_startswith`, `str_endswith`, `str_length`, and `unique`.
- Callers MUST validate with `schema.validate(frame, lazy=True)` after any pandas preparation. Pandera YAML MUST NOT encode apply-time transforms.
- String normalization needed before checks (for example lower/strip) MUST live in pandas beside the stage or pipeline, not in the YAML.
- A contract check MUST be a property of the column values. Sorting the frame on a contract column MUST NOT change the result.
- Model inputs come from the config role lists, not from this schema.
