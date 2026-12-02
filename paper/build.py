"""Fill the manuscript template with the numbers in results/numbers.json and
build manuscript.md, manuscript.tex, manuscript.bbl and manuscript.pdf.

    python paper/build.py            # needs pandoc, xelatex and bibtex for the PDF
    python paper/build.py --no-pdf   # Markdown and LaTeX only (pandoc), or
                                     # Markdown only when pandoc is missing

Citations are written as [@key] (or @key in running text) in the template.
The keys live in paper/references.bib and the numbered reference list is
produced by BibTeX (natbib, style unsrtnat), so the list cannot drift from the
citations. The build stops if a cited key is missing from the .bib file, if an
entry of the .bib file is never cited, or if LaTeX reports an unresolved
citation.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BIB = HERE / "references.bib"

PANDOC = ["--from", "markdown+pipe_tables+table_captions+implicit_figures",
          "--number-sections", "--standalone",
          "--natbib", "-V", "biblio-style=unsrtnat", "-V", "natbiboptions=numbers,sort&compress",
          "-V", "geometry:margin=1in", "-V", "fontsize=10pt",
          "-V", "colorlinks=true", "-V", "linkcolor=black", "-V", "citecolor=black", "-V", "urlcolor=blue",
          "-H", "preamble.tex"]


# --------------------------------------------------------------------------
# numbers
# --------------------------------------------------------------------------
def fill_one(template_path: Path, out_path: Path, numbers: dict) -> None:
    template = template_path.read_text()
    used = set(re.findall(r"\{\{(\w+)\}\}", template))
    missing = sorted(k for k in used if k not in numbers)
    if missing:
        sys.exit(f"{template_path.name}: placeholders without a value in results/numbers.json: {missing}")
    out_path.write_text(re.sub(r"\{\{(\w+)\}\}", lambda m: numbers[m.group(1)], template))
    print(f"{out_path.relative_to(ROOT)} written ({len(used)} distinct values filled in from results/numbers.json)")


def fill() -> None:
    numbers = json.loads((ROOT / "results" / "numbers.json").read_text())
    fill_one(HERE / "manuscript.template.md", HERE / "manuscript.md", numbers)
    fill_one(ROOT / "README.template.md", ROOT / "README.md", numbers)


# --------------------------------------------------------------------------
# citations
# --------------------------------------------------------------------------
def bib_entries(path: Path = BIB) -> dict[str, dict[str, str]]:
    """Entries of a BibTeX file as {key: {"type": ..., field: value, ...}}.

    A small reader for the well-formed file kept in this repository: one entry
    per @type{key, ...} block and one `field = {value},` per line.
    """
    entries: dict[str, dict[str, str]] = {}
    key = None
    for line in path.read_text().splitlines():
        head = re.match(r"\s*@(\w+)\s*\{\s*([^,\s]+)\s*,", line)
        if head:
            key = head.group(2)
            if key in entries:
                sys.exit(f"{path.name}: duplicate key {key}")
            entries[key] = {"type": head.group(1).lower()}
            continue
        field = re.match(r"\s*(\w+)\s*=\s*\{(.*)\},?\s*$", line)
        if field and key is not None:
            entries[key][field.group(1).lower()] = field.group(2)
    return entries


def cited_keys(markdown: str) -> list[str]:
    """Citation keys in pandoc Markdown, in order of first appearance."""
    seen: list[str] = []
    for key in re.findall(r"(?<![\w.`])@([A-Za-z][A-Za-z0-9_]*)", markdown):
        if key not in seen:
            seen.append(key)
    return seen


def check_citations() -> None:
    entries = bib_entries()
    cited = cited_keys((HERE / "manuscript.md").read_text())
    unknown = [k for k in cited if k not in entries]
    unused = [k for k in entries if k not in cited]
    if unknown:
        sys.exit(f"cited in the manuscript but missing from references.bib: {unknown}")
    if unused:
        sys.exit(f"in references.bib but never cited in the manuscript: {unused}")
    print(f"citations: {len(cited)} keys cited, all present in references.bib, none unused")


# --------------------------------------------------------------------------
# pandoc and LaTeX
# --------------------------------------------------------------------------
def pandoc_tex() -> None:
    subprocess.run(["pandoc", "manuscript.md", "-o", "manuscript.tex"] + PANDOC, cwd=HERE, check=True)
    print("paper/manuscript.tex written")


def latex_pdf() -> None:
    """Run xelatex, bibtex, xelatex, xelatex in a scratch directory."""
    with tempfile.TemporaryDirectory() as scratch:
        tmp = Path(scratch)
        shutil.copy(HERE / "manuscript.tex", tmp)
        shutil.copy(BIB, tmp)
        shutil.copytree(HERE / "figures", tmp / "figures")
        steps = [["xelatex", "-interaction=nonstopmode", "-halt-on-error", "manuscript.tex"],
                 ["bibtex", "manuscript"],
                 ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "manuscript.tex"],
                 ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "manuscript.tex"]]
        for cmd in steps:
            done = subprocess.run(cmd, cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if done.returncode != 0:
                tail = done.stdout.decode("utf-8", "replace").splitlines()[-40:]
                sys.exit(f"{' '.join(cmd)} failed:\n" + "\n".join(tail))
        blg = (tmp / "manuscript.blg").read_text(errors="replace")
        warnings = [line for line in blg.splitlines() if line.startswith("Warning--")]
        log = (tmp / "manuscript.log").read_text(errors="replace")
        unresolved = sorted(set(re.findall(r"Citation `([^']+)' on page", log)))
        if warnings or unresolved or "There were undefined" in log:
            sys.exit("BibTeX or LaTeX reported problems with the references:\n"
                     + "\n".join(warnings + [f"unresolved citation: {k}" for k in unresolved]))
        n_refs = len(re.findall(r"\\bibitem", (tmp / "manuscript.bbl").read_text()))
        shutil.copy(tmp / "manuscript.bbl", HERE / "manuscript.bbl")
        shutil.copy(tmp / "manuscript.pdf", HERE / "manuscript.pdf")
    print(f"paper/manuscript.pdf written ({n_refs} references, no BibTeX warnings, no unresolved citations)")


def main() -> None:
    fill()
    check_citations()
    if not shutil.which("pandoc"):
        if "--no-pdf" in sys.argv:
            return
        sys.exit("pandoc not found: install it, or run with --no-pdf")
    pandoc_tex()
    if "--no-pdf" in sys.argv:
        return
    if shutil.which("xelatex") and shutil.which("bibtex"):
        latex_pdf()
    else:
        print("xelatex or bibtex not found: skipped the PDF")


if __name__ == "__main__":
    main()
