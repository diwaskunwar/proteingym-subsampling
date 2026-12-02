"""Load the pinned ProteinGym score tables and build the sampling frame.

The sampling unit is the cell that ProteinGym itself averages over first:
one (UniProt ID, function type) pair, which holds one to four assays.  The
official leaderboard score of a model is

    theta = (1/5) * sum over function types h of
            (1/N_h) * sum over units u in h of y_u

where y_u is the mean per-assay metric of the model in unit u.  It is therefore
a stratified population mean with five strata and equal stratum weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PG = DATA / "proteingym_v1.3"

META_COLS = [
    "DMS ID",
    "Number of Mutants",
    "Selection Type",
    "UniProt ID",
    "MSA_Neff_L_category",
    "Taxon",
]
METRICS = ("Spearman", "AUC", "MCC", "NDCG", "Top_recall")
STRATA = ("Activity", "Binding", "Expression", "OrganismalFitness", "Stability")


@dataclass(frozen=True)
class Frame:
    """Everything the experiments need, for one metric."""

    metric: str
    assays: pd.DataFrame  # one row per assay
    units: pd.DataFrame  # one row per sampling unit
    Y: pd.DataFrame  # units x models, mean metric per unit
    models: pd.DataFrame  # one row per model (metadata + official score)

    @property
    def strata(self) -> np.ndarray:
        """Integer stratum code (0..4) of every unit, in row order of Y."""
        return self.units["stratum_code"].to_numpy()

    @property
    def weights(self) -> np.ndarray:
        """Weight of every unit in the official aggregate; sums to one."""
        return self.units["weight"].to_numpy()

    def theta(self) -> pd.Series:
        """Official aggregate of every model, recomputed from the units."""
        return pd.Series(self.weights @ self.Y.to_numpy(), index=self.Y.columns)


def read_scores(metric: str = "Spearman") -> pd.DataFrame:
    """Per-assay score table exactly as published by ProteinGym."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}")
    return pd.read_csv(PG / f"DMS_substitutions_{metric}_DMS_level.csv")


def read_summary(metric: str = "Spearman") -> pd.DataFrame:
    """Official leaderboard summary for one metric."""
    return pd.read_csv(PG / f"Summary_performance_DMS_substitutions_{metric}.csv")


def load_frame(metric: str = "Spearman", drop_incomplete: bool = True) -> Frame:
    """Build the sampling frame for one metric.

    Models with missing assays are dropped when ``drop_incomplete`` is true,
    because their official score is computed on a different set of assays.
    """
    raw = read_scores(metric)
    ref = pd.read_csv(PG / "DMS_substitutions_reference_subset.csv").set_index("DMS_id")
    model_cols = [c for c in raw.columns if c not in META_COLS]
    if drop_incomplete:
        model_cols = [c for c in model_cols if raw[c].notna().all()]

    assays = raw[META_COLS].rename(
        columns={
            "DMS ID": "assay",
            "Number of Mutants": "n_variants",
            "Selection Type": "stratum",
            "UniProt ID": "uniprot",
            "Taxon": "taxon",
        }
    )
    assays["unit"] = assays["uniprot"] + "|" + assays["stratum"]
    assays["seq_len"] = assays["assay"].map(ref["seq_len"]).to_numpy()
    assays["pg_version"] = assays["assay"].map(ref["ProteinGym_version"]).to_numpy()
    assays["assay_year"] = assays["assay"].map(ref["year"]).to_numpy()
    assays["cost_residues"] = assays["n_variants"] * assays["seq_len"]

    scores = raw[model_cols].copy()
    scores.insert(0, "unit", assays["unit"])
    Y = scores.groupby("unit", sort=True).mean()

    g = assays.groupby("unit", sort=True)
    units = pd.DataFrame(
        {
            "uniprot": g["uniprot"].first(),
            "stratum": g["stratum"].first(),
            "n_assays": g.size(),
            "cost_variants": g["n_variants"].sum(),
            "cost_residues": g["cost_residues"].sum(),
        }
    )
    units["stratum_code"] = units["stratum"].map({s: i for i, s in enumerate(STRATA)})
    n_h = units.groupby("stratum_code").size()
    units["weight"] = 1.0 / (len(STRATA) * units["stratum_code"].map(n_h))
    assert np.isclose(units["weight"].sum(), 1.0)
    assert (units.index == Y.index).all()

    meta_path = DATA / "model_metadata.csv"
    if meta_path.exists():
        models = pd.read_csv(meta_path).set_index("model")
    else:  # metadata not built yet: fall back to the official summary only
        s = read_summary("Spearman").set_index("Model_name")
        models = pd.DataFrame({"type": s["Model type"]})
    models = models.reindex(model_cols)
    summ = read_summary(metric).set_index("Model_name")
    score_col = [c for c in summ.columns if c.startswith("Average_")][0]
    models["official_score"] = summ[score_col].reindex(model_cols).to_numpy()

    return Frame(metric=metric, assays=assays, units=units, Y=Y, models=models)


def stratum_index(strata: np.ndarray) -> list[np.ndarray]:
    """Row positions of the units of each stratum."""
    return [np.flatnonzero(strata == h) for h in range(len(STRATA))]
