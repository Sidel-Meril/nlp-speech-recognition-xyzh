---
name: notebook-report
description: >-
  Restructures a finished analysis notebook into a report notebook that follows a
  given section outline, then executes it and exports a 5–6 page PDF whose figures
  pass .claude/rules/figure-editorial.md and whose cells follow .claude/rules/notebook.md.
  Use when the user has a ready notebook and asks to turn it into a report, fit it to a
  structure or page budget, tag its cells for export, or produce the PDF.
---

# Notebook report

Inputs:

- **Notebook**: a finished `.ipynb` whose analysis already works. Required.
- **Structure**: the section outline the report must follow. Optional. It is one of a markdown
  file of headings, a notebook whose markdown headings form the outline, or a list in the
  request. With no structure, use [default-structure.md](default-structure.md).
- **Audience and question**: optional. If absent, infer them from the notebook's own markdown
  and say what you inferred in the summary.

Outputs, for an input `notebooks/<stem>.ipynb`:

- `notebooks/<stem>-report.ipynb`: executed, tagged, following the structure.
- `notebooks/<stem>-report.pdf`: 5–6 pages.
- `.cache/figure-review/<stem>/figNN_<slug>.png`: one 300 dpi PNG per figure. These are the
  exact files the PDF embeds.

Never overwrite the input notebook. The report reorganizes and explains the analysis. It does
not change it. If a number in the report differs from the input notebook's output, stop and
find out why before you continue.

Rules that bind this skill: `.claude/rules/notebook.md` (tags, visible core, markdown, page
budget) and `.claude/rules/figure-editorial.md` (every figure). `notebook.md` caps the PDF at
6 pages, so the target is 5–6 pages. Do not pad a short report to reach 5 pages. Report the
real count instead.

## Workflow

### 1. Read and map

1. Read the whole input notebook, including its outputs. Also read the stage functions in
   `src/` that it calls. Notebooks call stage functions (`layout.md`), so the report should
   call them too and not reimplement them.
2. Write down the **one question** the report answers and the **claims** that answer it. A
   claim is a sentence a reader could check against a number or a figure.
3. Map every input cell to exactly one fate: a **helper** (imports, paths, style, dtype casts,
   utility bodies), the **core** (filters, estimator or test, plotted variables, the numbers
   behind a claim), an **evidence chart** (supports exactly one claim), or **drop**
   (exploratory prints, `.head()`, superseded attempts, duplicate charts, timing that is not
   the result). Dropping a cell removes it from the report only. Its computation must not be
   needed by a kept cell.
4. Map the claims onto the structure's sections. A section with no material gets one honest
   sentence ("No held-out set exists, so …"). Do not invent content to fill it.

### 2. Build the report notebook

Copy the input to `notebooks/<stem>-report.ipynb` and rebuild it in this cell order:

1. **Setup cell**, tagged `remove_cell`: `%matplotlib inline`, every import, paths, the
   matplotlib style below, and every helper body. This must be the first code cell.
2. **Title and summary** in markdown: the question, the data in human terms (never the
   filename, E16 note in `figure-editorial.md`), and the key finding in 3–5 sentences.
3. **The outline's sections, in order.** Each heading appears exactly as the structure gives it.
   Inside a section:
   - Markdown that states the claim before its evidence. Explanations are markdown, not
     comments.
   - A **visible core cell** that calls a helper and passes the scientific choices as
     arguments: the filter, the columns, the estimator, the grouping. A reviewer must be
     able to see them without opening a helper.
   - For a chart: a markdown **caption** (`**Figure N.** …`) and then a short
     **interpretation**, in that order, right after the chart cell.
4. Tag a technical cell that must run but would print into the report with `%%capture` or
   `remove_output`. Never tag a core cell or a chart cell `hide-input`, `remove_cell`, or
   `remove_output`.

Style and figure helper for the setup cell. Adapt the sizes. Keep the behavior:

```python
FIG_DIR = Path(".cache/figure-review") / "<stem>"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TEXT_WIDTH_IN = 6.5  # nbconvert LaTeX: Letter page, 1 in margins

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 8,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
             "#0072B2", "#D55E00", "#CC79A7", "#000000"]

def show_figure(fig, number, slug):
    """Write the reviewed PNG and embed that same file, so the PDF shows what was inspected."""
    path = FIG_DIR / f"fig{number:02d}_{slug}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    display(Image(filename=str(path), width=int(fig.get_figwidth() * 96)))
    return path
```

The figure is never shown as a separate inline matplotlib render. Write no PDF or SVG of a
figure. Size figures at `TEXT_WIDTH_IN` wide (or half of it for a small panel) and at most
about 3 in tall. Keep each colour bound to one category across the whole report (E38).

### 3. Edit the figures

For each evidence chart, before you execute:

- Number it in report order. Give it a title that states the finding the data supports
  (E04, E06), e.g. "Figure 2. Word error rate falls with LM weight up to 0.6".
- Pick the chart for the question (E07–E15). Merge charts that answer the same question into
  one multipanel figure with bold lowercase panel labels (E28). Delete a chart that answers no
  claim (E02).
- Axes: variable and unit in parentheses, and named transformations such as log or normalized
  (E16–E25). A categorical axis gets no invented unit.
- Encode meaning with more than colour: markers, line styles, or direct labels (E39). Use
  Okabe–Ito for categories and viridis for continuous values.
- Uncertainty, sample size, and summaries are stated where they matter (E49–E58). The caption
  names n, the experimental unit, source columns, filters, aggregation, missing-data
  handling, and any fitted model or test (E66–E74).

### 4. Execute

Execute before any PDF conversion. `TagRemovePreprocessor` runs before execute, so a combined
command would drop the setup cell before it runs.

```bash
uv run jupyter nbconvert notebooks/<stem>-report.ipynb \
  --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200
```

Then run the structural check:

```bash
uv run python .claude/skills/notebook-report/check_report.py \
  notebooks/<stem>-report.ipynb --structure <outline file or omit for default>
```

Fix every `FAIL` and execute again. A `WARN` needs a fix or a stated reason in your summary.

### 5. Review every PNG

Open every PNG in `.cache/figure-review/<stem>/` with the Read tool, together with its caption
cell. For each figure, list every requirement ID E01–E90 as pass, fail, or N/A. A filename, a
dpi value, or a glance is not this review. Reject a figure for any applicable failure,
including an axis that hides a series, a band or grid over the data, an annotation crossing
observations, a legend word that does not match the mark, or a title that claims more than the
points show. `.claude/examples/wrong-plot.py` is the rejection example and
`.claude/examples/good-plot.py` is the reference.

When a figure fails, fix the plotting code, execute again (step 4), and review every affected
PNG again. Do not write the PDF until every applicable requirement passes for every PNG from
the latest execution.

### 6. Render the PDF and fit the page budget

```bash
uv run jupyter nbconvert notebooks/<stem>-report.ipynb \
  --to pdf --output-dir notebooks --output <stem>-report \
  --TagRemovePreprocessor.enabled=True \
  --TagRemovePreprocessor.remove_input_tags=hide-input \
  --TagRemovePreprocessor.remove_all_outputs_tags=remove_output \
  --TagRemovePreprocessor.remove_cell_tags=remove_cell
uv run python .claude/skills/notebook-report/check_report.py \
  notebooks/<stem>-report.ipynb --structure <outline> --pdf notebooks/<stem>-report.pdf
```

The checker counts pages. If the count is over 6, cut in this order and loop back through
steps 4–6:

1. Visible scaffolding: long printed frames, `repr` dumps, warnings, and progress bars. Use
   `%%capture`, `remove_output`, or an aggregated table of at most ~10 rows.
2. Redundant prose: one claim, one paragraph. Shorten captions to the required facts.
3. Redundant figures: merge the panels that share a question. Drop a chart whose claim is
   already stated by a number in the text.
4. Figure height: shrink only while text stays at 6 pt or larger at print size (E27).

Never cut the evidence behind a claim in the conclusion. Never move a core cell into a
helper to save space. Never shrink fonts below 6 pt. If the report still cannot fit, stop and
tell the user which claims compete for space.

Open the PDF and look at the pages. Check that nothing is clipped, no figure is split from its
caption, and no code cell runs off the page.

## Return

- `notebooks/<stem>-report.ipynb` with execution outputs.
- `notebooks/<stem>-report.pdf`, with its page count.
- A short summary: the question and the claims, the dropped cells and why, and the figure
  review table (figure → failed IDs fixed, N/A IDs). Also list any checker `WARN` left with
  its reason.
