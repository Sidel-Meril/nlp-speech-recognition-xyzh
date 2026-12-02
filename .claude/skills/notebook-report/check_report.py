"""Structural checks for a report notebook built by the notebook-report skill.

Usage:
    python check_report.py REPORT.ipynb [--structure OUTLINE] [--pdf REPORT.pdf]
                           [--min-pages 5] [--max-pages 6]

OUTLINE is a markdown file or a notebook. Its heading lines are the required sections, in
order. The default is default-structure.md beside this script.

This checks tags, execution, ordering, and page count. It does not review figures; that is
the editorial review in SKILL.md step 5.
Exit code 1 when any FAIL is reported.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HIDE_TAGS = {"hide-input", "remove_cell", "remove_output"}
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
NUMBERING = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[A-Z]\.)\s+")
MAX_VISIBLE_TEXT_LINES = 25


def source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else src


def tags(cell: dict) -> set[str]:
    return set(cell.get("metadata", {}).get("tags", []))


def norm(heading: str) -> str:
    text = re.sub(r"[*_`]", "", heading).strip()
    return NUMBERING.sub("", text).casefold()


def headings_in_text(text: str) -> list[str]:
    in_fence = False
    found = []
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        match = None if in_fence else HEADING.match(line)
        if match:
            found.append(match.group(2))
    return found


def outline(path: Path) -> list[str]:
    if path.suffix == ".ipynb":
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        text = "\n".join(source(c) for c in cells if c["cell_type"] == "markdown")
    else:
        text = path.read_text(encoding="utf-8")
    return headings_in_text(text)


def has_image(cell: dict) -> bool:
    return any(
        "image/png" in out.get("data", {}) or "image/jpeg" in out.get("data", {})
        for out in cell.get("outputs", [])
    )


def visible_text_lines(cell: dict) -> int:
    lines = 0
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream":
            lines += source({"source": out.get("text", "")}).count("\n")
        elif "text/plain" in out.get("data", {}) and "text/html" not in out.get("data", {}):
            lines += source({"source": out["data"]["text/plain"]}).count("\n")
    return lines


def pdf_pages(path: Path) -> int:
    try:
        from pypdf import PdfReader

        return len(PdfReader(str(path)).pages)
    except ImportError:
        raw = path.read_bytes()
        return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", raw))


def check(nb_path: Path, structure: Path, pdf: Path | None, lo: int, hi: int) -> list[tuple]:
    results: list[tuple[str, str, str]] = []

    def add(status: str, name: str, detail: str) -> None:
        results.append((status, name, detail))

    cells = json.loads(nb_path.read_text(encoding="utf-8"))["cells"]
    code = [(i, c) for i, c in enumerate(cells) if c["cell_type"] == "code"]

    # Setup cell
    if not code:
        add("FAIL", "setup cell", "notebook has no code cell")
    else:
        i, first = code[0]
        ok_magic = "%matplotlib inline" in source(first)
        ok_tag = "remove_cell" in tags(first)
        status = "PASS" if ok_magic and ok_tag else "FAIL"
        add(status, "setup cell", f"cell {i}: %matplotlib inline={ok_magic}, remove_cell={ok_tag}")

    # Executed, no errors
    unexecuted = [i for i, c in code if c.get("execution_count") is None and source(c).strip()]
    add("FAIL" if unexecuted else "PASS", "executed", f"unexecuted cells: {unexecuted or 'none'}")
    errors = [
        i for i, c in code if any(o.get("output_type") == "error" for o in c.get("outputs", []))
    ]
    add("FAIL" if errors else "PASS", "no errors", f"cells with error output: {errors or 'none'}")

    # Charts: visible, followed by caption and interpretation markdown
    charts = [(i, c) for i, c in code if has_image(c)]
    hidden = [i for i, c in charts if tags(c) & HIDE_TAGS]
    add("FAIL" if hidden else "PASS", "chart cells visible",
        f"chart cells tagged hide/remove: {hidden or 'none'}")
    orphan = []
    for i, _ in charts:
        nxt = cells[i + 1] if i + 1 < len(cells) else None
        if nxt is None or nxt["cell_type"] != "markdown" or not source(nxt).strip():
            orphan.append(i)
    add("FAIL" if orphan else "PASS", "chart then markdown",
        f"charts not followed by markdown: {orphan or 'none'}")
    md_all = "\n".join(source(c) for c in cells if c["cell_type"] == "markdown")
    captions = re.findall(r"\*\*Figure\s+(\d+)\.", md_all)
    numbers = [int(n) for n in captions]
    seq_ok = numbers == list(range(1, len(numbers) + 1)) and len(numbers) >= len(charts)
    add("PASS" if seq_ok else "FAIL", "figure captions",
        f"{len(charts)} charts, caption numbers {numbers or 'none'} (need 1..N, one per chart)")

    # Structure
    required = outline(structure)
    present = [norm(h) for h in headings_in_text(md_all)]
    pos, missing, order_ok = -1, [], True
    for h in required:
        key = norm(h)
        if key not in present:
            missing.append(h)
            continue
        idx = present.index(key)
        order_ok &= idx > pos
        pos = max(pos, idx)
    status = "FAIL" if missing or not order_ok else "PASS"
    add(status, "structure", f"missing: {missing or 'none'}; in order: {order_ok}")

    # Scaffolding in the visible report
    visible = [(i, c) for i, c in code if not tags(c) & {"remove_cell", "remove_output"}]
    noisy = [i for i, c in visible
             if any(o.get("output_type") == "stream" and o.get("name") == "stderr"
                    for o in c.get("outputs", []))]
    add("WARN" if noisy else "PASS", "no stderr in report", f"cells: {noisy or 'none'}")
    long_out = [i for i, c in visible if visible_text_lines(c) > MAX_VISIBLE_TEXT_LINES]
    add("WARN" if long_out else "PASS", "no long printed output",
        f">{MAX_VISIBLE_TEXT_LINES} text lines: {long_out or 'none'}")
    timing = [i for i, c in visible if re.search(r"^\s*%%?(timeit|time)\b", source(c), re.M)]
    add("WARN" if timing else "PASS", "timing magics", f"visible timing cells: {timing or 'none'}")
    hidden_core = [i for i, c in code[1:] if "remove_cell" in tags(c) and has_image(c)]
    add("FAIL" if hidden_core else "PASS", "no removed chart cells",
        f"cells: {hidden_core or 'none'}")

    # PDF
    if pdf is not None:
        if not pdf.exists():
            add("FAIL", "pdf pages", f"{pdf} does not exist")
        else:
            n = pdf_pages(pdf)
            if n > hi:
                add("FAIL", "pdf pages", f"{n} pages > {hi}")
            elif n < lo:
                add("WARN", "pdf pages", f"{n} pages < {lo} (do not pad; report it)")
            else:
                add("PASS", "pdf pages", f"{n} pages")
            if pdf.stat().st_mtime < nb_path.stat().st_mtime:
                add("FAIL", "pdf fresh", "PDF is older than the notebook; render it again")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--structure", type=Path, default=HERE / "default-structure.md")
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--min-pages", type=int, default=5)
    parser.add_argument("--max-pages", type=int, default=6)
    args = parser.parse_args()

    results = check(args.notebook, args.structure, args.pdf, args.min_pages, args.max_pages)
    width = max(len(name) for _, name, _ in results)
    for status, name, detail in results:
        print(f"{status:<4}  {name:<{width}}  {detail}")
    failed = any(status == "FAIL" for status, _, _ in results)
    print("report checks failed" if failed else "report checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
