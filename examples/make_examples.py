"""Write example score files: two public models "scored" on a released panel.

They let you try the estimator without running a model:

    python -m pgsub estimate --panel panels/n40_seed1_cut3.csv \
        --scores examples/scores_VenusREM_n40_seed1_cut3.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pgsub.data import read_scores  # noqa: E402

raw = read_scores("Spearman").set_index("DMS ID")
for panel_name in ("n40_seed1", "n40_seed1_cut3"):
    panel = pd.read_csv(ROOT / "panels" / f"{panel_name}.csv")
    for model in ("ESM2 (650M)", "VenusREM"):
        tag = model.replace(" ", "_").replace("(", "").replace(")", "")
        out = ROOT / "examples" / f"scores_{tag}_{panel_name}.csv"
        pd.DataFrame({"DMS_id": panel["DMS_id"],
                      "score": raw.loc[panel["DMS_id"], model].to_numpy()}).to_csv(out, index=False)
        print(out.relative_to(ROOT))
