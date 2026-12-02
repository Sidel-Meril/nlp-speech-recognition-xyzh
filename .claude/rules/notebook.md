---
paths:
  - "**/*.ipynb"
---

# Notebook report

The key words MUST, MUST NOT, SHOULD, and MAY are used as in RFC 2119.

A notebook MUST run in Jupyter and MUST export to a human-readable report of at most 6 pages, with charts and explanations and without technical scaffolding:

```bash
jupyter nbconvert report.ipynb --to pdf \
  --TagRemovePreprocessor.enabled=True \
  --TagRemovePreprocessor.remove_input_tags=hide-input \
  --TagRemovePreprocessor.remove_all_outputs_tags=remove_output \
  --TagRemovePreprocessor.remove_cell_tags=remove_cell
```

Bare `jupyter nbconvert report.ipynb --to pdf` does not apply these tags. The flags above are required.

## Visible core and hidden helpers

Technical code MUST live in helpers: imports, paths, dtype casts, style, and utility bodies. A helper cell MUST be tagged `remove_cell` when the report does not need its output, or `hide-input` when only its output belongs in the report.

The crucial core MUST NOT be tagged `hide-input`, `remove_cell`, or `remove_output`. That core is what a human reviews: the filter, the estimator or test, the plotted variables, and the markdown that states the claim. The visible cell MUST call the helper with those choices. The choices MUST NOT be buried inside the helper.

```python
# tagged remove_cell — helper body is technical
def yearly_mean(frame, value, year):
    return frame.groupby(year, observed=True)[value].mean()
```

```python
# no hide tag — the reviewer must see the series and the claim
yearly_mean(readings, value="pm25", year="year").plot()
```

## Cell tags

| Tag | Effect in the exported document |
| --- | --- |
| `hide-input` | Hide code, retain its output |
| `remove_output` | Hide output, retain code |
| `remove_cell` | Remove the entire cell |

## Markdown

Explanations MUST be markdown, not comments. `#` is a main section, `##` a subsection, `**text**` bold, `*text*` italic, `> text` a highlighted quotation, `$x^2$` an inline equation, and `$$...$$` a display equation. Each chart MUST be followed by a short interpretation.

## Magic commands

| Command | Purpose |
| --- | --- |
| `%matplotlib inline` | Display plots in notebook output |
| `%timeit` | Benchmark code execution |
| `%%time` | Measure execution time of a cell |
| `%%capture` | Capture and suppress cell output |
| `%%writefile` | Save cell contents to a file |

The first code cell MUST run `%matplotlib inline` so charts are stored and appear in the PDF; tag that setup cell `remove_cell`. Use `%timeit` and `%%time` only when the timing is the reported result; otherwise tag that cell `remove_cell`. Use `%%capture` on a technical cell that would print into the report. Use `%%writefile` only to emit a helper module the notebook then imports, and tag that cell `remove_cell`.

## Page budget

Stay within 6 pages: few sections, one chart per claim, no full-frame prints, no warning walls, and no untagged boilerplate.
