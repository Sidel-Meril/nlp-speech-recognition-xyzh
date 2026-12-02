# Code style

- Python 3.13. Format and lint with Ruff: line length 100, rules E, F, I, UP.
- Start modules with `from __future__ import annotations`.
- Records use `@attrs.define(frozen=True, slots=True)`. Use `attrs`, not `dataclasses`.
- A stage script keeps its behavior in `run` and the function `run` calls. `main` only parses arguments.
- Build tabular columns with vectorized pandas or `numpy.select`. Skip `DataFrame.apply` and row loops.
- Load contract YAML with `from pandera.io.pandas_io import from_yaml` and validate with `schema.validate(frame, lazy=True)`.
- Import order is stdlib, third party, then the repo package.

```python
@attrs.define(frozen=True, slots=True)
class Row:
    sentence_id: int
    domain: str
```
