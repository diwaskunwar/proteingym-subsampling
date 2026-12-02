"""List word sequences that the manuscript shares with other documents.

    python paper/check_overlap.py FILE_OR_FOLDER [FILE_OR_FOLDER ...]
    python paper/check_overlap.py --n 8 --json overlap.json my_other_paper/ source.txt

Reads paper/manuscript.md (prose only: tables, formulas, code and citation
keys are dropped), reads every .md, .tex, .txt or .rst file given
(folders are searched; .pdf too when pdftotext is installed), and reports each run of at least --n consecutive
words (default 6) that occurs in both.

This is a local aid for the author. It sees only the files it is given, so it
is not a substitute for a similarity report from iThenticate or Turnitin,
which compare against published papers and the web.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT_SUFFIXES = {".md", ".tex", ".txt", ".rst", ".markdown"}


def prose(text: str) -> str:
    """Strip markup that is not running text from Markdown or LaTeX source."""
    text = re.sub(r"(?s)\\begin\{(equation|align|table|tabular|figure|lstlisting|verbatim)\*?\}.*?\\end\{\1\*?\}", " ", text)
    text = re.sub(r"(?s)\$\$.*?\$\$", " ", text)          # display maths
    text = re.sub(r"\$[^$\n]*\$", " ", text)                # inline maths
    text = re.sub(r"(?s)```.*?```", " ", text)              # code blocks
    text = re.sub(r"`[^`\n]*`", " ", text)                  # inline code
    text = re.sub(r"(?m)^\s*\|.*\|\s*$", " ", text)         # pipe-table rows
    text = re.sub(r"(?m)^%.*$", " ", text)                  # LaTeX comment lines
    text = re.sub(r"\[?-?@[A-Za-z][\w:.-]*(;\s*-?@[A-Za-z][\w:.-]*)*\]?", " ", text)   # pandoc citations
    text = re.sub(r"\\(cite[a-z]*|ref|eqref|label|url|href|includegraphics|input|bibliography)\*?(\[[^\]]*\])*\{[^}]*\}", " ", text)
    text = re.sub(r"\\[A-Za-z]+\*?", " ", text)             # remaining LaTeX commands, keep their arguments
    text = re.sub(r"https?://\S+", " ", text)
    return text


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:['’][a-z]+)?", prose(text).lower())


def shared_runs(a: list[str], b: list[str], n: int = 6) -> list[tuple[int, int]]:
    """Maximal stretches of `a`, as (start, length), covered by n-grams that also occur in `b`."""
    if len(a) < n or len(b) < n:
        return []
    grams = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
    hit = [tuple(a[i:i + n]) in grams for i in range(len(a) - n + 1)]
    runs, i = [], 0
    while i < len(hit):
        if hit[i]:
            j = i
            while j + 1 < len(hit) and hit[j + 1]:
                j += 1
            runs.append((i, j - i + n))
            i = j + 1
        else:
            i += 1
    return runs


def read_any(path: Path) -> str | None:
    if path.suffix.lower() in TEXT_SUFFIXES:
        return path.read_text(errors="replace")
    if path.suffix.lower() == ".pdf" and shutil.which("pdftotext"):
        done = subprocess.run(["pdftotext", "-q", str(path), "-"], stdout=subprocess.PIPE)
        return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else None
    return None


def collect(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files += sorted(q for q in p.rglob("*") if q.is_file() and (q.suffix.lower() in TEXT_SUFFIXES or q.suffix.lower() == ".pdf"))
        elif p.is_file():
            files.append(p)
        else:
            print(f"not found, skipped: {raw}", file=sys.stderr)
    return files


def compare(manuscript: Path, others: list[Path], n: int) -> dict:
    a = tokens(manuscript.read_text(errors="replace"))
    covered = [False] * len(a)
    report = {"manuscript": str(manuscript), "manuscript_words": len(a), "n": n, "documents": []}
    for path in others:
        if path.resolve() == manuscript.resolve():
            continue
        text = read_any(path)
        if text is None:
            report["documents"].append({"file": str(path), "skipped": "unreadable type"})
            continue
        b = tokens(text)
        runs = shared_runs(a, b, n)
        for start, length in runs:
            for k in range(start, start + length):
                covered[k] = True
        report["documents"].append({
            "file": str(path), "words": len(b), "shared_runs": len(runs),
            "shared_words": sum(length for _, length in runs),
            "longest_run": max((length for _, length in runs), default=0),
            "runs": [" ".join(a[s:s + length]) for s, length in sorted(runs, key=lambda r: -r[1])],
        })
    report["covered_words"] = sum(covered)
    report["covered_share"] = round(sum(covered) / max(len(a), 1), 5)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="files or folders to compare the manuscript with")
    ap.add_argument("--manuscript", default=str(HERE / "manuscript.md"))
    ap.add_argument("--n", type=int, default=6, help="shortest shared run of words to report (default 6)")
    ap.add_argument("--json", help="also write the full report to this file")
    ap.add_argument("--show", type=int, default=5, help="shared runs to print per document (default 5)")
    args = ap.parse_args()

    report = compare(Path(args.manuscript), collect(args.paths), args.n)
    print(f"manuscript: {report['manuscript_words']} words of prose; shortest run reported: {args.n} words\n")
    for doc in report["documents"]:
        if "skipped" in doc:
            print(f"{doc['file']}: skipped ({doc['skipped']})")
            continue
        print(f"{doc['file']}: {doc['words']} words, {doc['shared_runs']} shared runs, "
              f"{doc['shared_words']} shared words, longest {doc['longest_run']}")
        for run in doc["runs"][:args.show]:
            print(f"    \"{run}\"")
    print(f"\nwords of the manuscript inside a shared run: {report['covered_words']} "
          f"of {report['manuscript_words']} ({100 * report['covered_share']:.2f}%)")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
