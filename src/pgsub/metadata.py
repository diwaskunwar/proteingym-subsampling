"""Build data/model_metadata.csv: type, year and family of every leaderboard model.

Type and year come from ProteinGym's own leaderboard summary.  The year is the
one printed in the leaderboard's reference for the model.  Three models have a
reference without a year, or no reference; their years are set by hand below
and the reason is recorded in the ``year_source`` column.

A *family* groups checkpoints that differ only in size, ensembling or a
hyper-parameter (for example the six ESM-2 sizes).  Families are used to keep
near-duplicates of a target model out of its reference set.
"""
from __future__ import annotations

import re

import pandas as pd

from .data import DATA, read_summary

# (pattern, family). First match wins; unmatched models are their own family.
FAMILY_RULES = [
    (r"^AIDO Protein-RAG", "AIDO Protein-RAG"),
    (r"^ProSST", "ProSST"),
    (r"^S[23]F", "S2F/S3F"),
    (r"^ProtSSN", "ProtSSN"),
    (r"^SaProt", "SaProt"),
    (r"^TranceptEVE", "TranceptEVE"),
    (r"^Tranception", "Tranception"),
    (r"^EVE ", "EVE"),
    (r"^DeepSequence", "DeepSequence"),
    (r"^MSA Transformer", "MSA Transformer"),
    (r"^ESM-1v", "ESM-1v"),
    (r"^ESM2", "ESM2"),
    (r"^ESM-C", "ESM-C"),
    (r"^VESPA", "VESPA"),
    (r"^Progen2", "Progen2"),
    (r"^Progen3", "Progen3"),
    (r"^xTrimoPGLM", "xTrimoPGLM"),
    (r"^RITA", "RITA"),
    (r"^CARP", "CARP"),
    (r"^Unirep", "Unirep"),
    (r"^MIF", "MIF"),
]

# Models whose leaderboard reference carries no "(YYYY)".
MANUAL_YEAR = {
    "PoET (200M)": (2023, "leaderboard reference links the NeurIPS 2023 proceedings"),
    "ESM-C (300M)": (2024, "ESM Cambrian release, December 2024"),
    "ESM-C (600M)": (2024, "ESM Cambrian release, December 2024"),
}


def family_of(name: str) -> str:
    for pattern, fam in FAMILY_RULES:
        if re.search(pattern, name):
            return fam
    return name


def build() -> pd.DataFrame:
    s = read_summary("Spearman")
    out = pd.DataFrame(
        {
            "model": s["Model_name"],
            "type": s["Model type"],
            "official_rank_spearman": s["Model_rank"],
            "official_spearman": s["Average_Spearman"],
        }
    )
    year = s["References"].astype(str).str.extract(r"\((\d{4})\)")[0].astype(float)
    source = year.map(lambda v: "leaderboard reference" if v == v else "")
    for name, (yr, why) in MANUAL_YEAR.items():
        hit = out["model"] == name
        year[hit] = yr
        source[hit] = why
    out["year"] = year.astype("Int64")
    out["year_source"] = source
    out["family"] = out["model"].map(family_of)
    out["structure_aware"] = out["type"].str.contains("Structure")
    out["uses_msa"] = out["type"].str.contains("MSA")
    return out


def main() -> None:
    out = build()
    out.to_csv(DATA / "model_metadata.csv", index=False)
    fam = out.groupby("family").size()
    print(f"{len(out)} models, {out['family'].nunique()} families, "
          f"{(fam > 1).sum()} families with more than one member")
    print(out["year"].value_counts(dropna=False).sort_index().to_string())


if __name__ == "__main__":
    main()
