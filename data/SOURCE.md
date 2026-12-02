# Where the input tables come from

Everything in `proteingym_v1.3/` was copied without change from the public
ProteinGym repository, https://github.com/OATML-Markslab/ProteinGym, at commit
`144fe22b07dfaeec2b366f2346203a9838a55b4c` (24 March 2026), which holds the
tables of release v1.3 (doi:10.5281/zenodo.15293562). ProteinGym is distributed
under the MIT licence; its licence file is included as `LICENSE_ProteinGym`.

| File here | Path in the ProteinGym repository |
|---|---|
| `DMS_substitutions_<metric>_DMS_level.csv` | `benchmarks/DMS_zero_shot/substitutions/<metric>/` |
| `Summary_performance_DMS_substitutions_<metric>.csv` | `benchmarks/DMS_zero_shot/substitutions/<metric>/` |
| `DMS_substitutions_reference_subset.csv` | `reference_files/DMS_substitutions.csv`, 19 of its 46 columns (sequences and file names dropped) |

`<metric>` is one of Spearman, AUC, MCC, NDCG, Top_recall.

`model_metadata.csv` is built from the Spearman summary by `python -m pgsub.metadata`:
model type and year come from the leaderboard, families from the naming rules
in `src/pgsub/metadata.py`, and three years were set by hand (recorded in the
`year_source` column).

If you use these tables, cite ProteinGym:
Notin P, Kollasch AW, Ritter D, et al. ProteinGym: large-scale benchmarks for
protein fitness prediction and design. NeurIPS 2023 (Datasets and Benchmarks).
