# CroPI: Crop Production Index reproducibility code

Version 1.0.0 · 2026-12-22 · MIT licence

This repository contains the custom Python analysis chain for the manuscript:

> A satellite crop production index reveals early signals of regional production shortfalls

The associated data record is **Global Crop Production Index (CroPI) and associated analysis data**, Science Data Bank, https://doi.org/10.57760/sciencedb.01g2f.

## Reproduction boundary

The analysis driver starts from archived CroPI raster products and associated inputs. It regenerates regional statistics, production-anomaly benchmarks, climate and risk tables, and sensitivity analyses. A separate script rebuilds 11 Source Data workbooks. The figure script renders 31 main and supplementary panels; by default it uses the published reference outputs, and it renders fresh outputs when `figures.use_reference_outputs` is set to `false`. The upstream raw-NDVI preprocessing chain that produces VCIx, CALF and CroPI is outside this release boundary; the archived CroPI products analysed in the paper are supplied by ScienceDB. Final journal composites were assembled from the generated panels with manual layout adjustments.

## 1. Download and environment

Download and extract the ScienceDB archive, then create a clean Python 3.10+ environment:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements-tested.txt` records the exact package versions used for the release verification.

## 2. Link the ScienceDB data

```bash
python scripts/prepare_config.py \
  --science-db-dir /path/to/CroPI_Global_Analysis_Data \
  --output run_workspace/config.yaml
```

Only the generated local configuration contains absolute paths. The repository template and downloaded data remain unchanged. Required inputs, published reference outputs and the eleven Source Data workbooks are checked before the configuration is written.

## 3. Run and verify

```bash
python run_all.py --config run_workspace/config.yaml
python scripts/verify_outputs.py --config run_workspace/config.yaml
```

Useful bounded runs:

```bash
python run_all.py --config run_workspace/config.yaml --only s13
python run_all.py --config run_workspace/config.yaml --start s05
```

Rebuild all eleven main and supplementary Source Data workbooks without changing the archived inputs:

```bash
python scripts/build_source_data.py \
  --science-db-dir /path/to/CroPI_Global_Analysis_Data \
  --output-dir run_workspace/source_data \
  --report run_workspace/source_data_report.json
```

See `docs/REPRODUCTION_GUIDE.md` for expected headline values and verification rules. `docs/ENVIRONMENT.md` explains the optional PROJ_DATA setting for managed rasterio installations.

## Pipeline steps

| Step | Script | Output | Manuscript item |
|---|---|---|---|
| 01 | `s01_extract_quarterly_stats.py` | Quarterly regional CroPI tables | Fig. 1b, Fig. 3, Table S2 inputs |
| 02 | `s02_extract_annual_stats.py` | Annual regional CroPI tables and PAI | Fig. 1a,c,d; Fig. 2 |
| 02b | `s02b_extract_annual_q34_stats.py` | Selective Q3+Q4 annual table | Fig. 3d |
| 03 | `s03_climate_anomalies.py` | Climate and anomaly tables | Fig. 3c,d |
| 04 | `s04_region_indicators.py` | Zone correlations and area groups | Fig. 1a,c,d |
| 05 | `s05_roc_analysis.py` | Progressive ROC and AUC | Fig. 1b; Fig. S5 |
| 06 | `s06_risk_pathways.py` | Q1 groups and subsequent states | Fig. 3a,b |
| 07 | `s07_climate_risk_matrix.py` | Early-state × later-weather matrices | Fig. 3c,d |
| 08 | `s08_component_classes_trends.py` | Components, trends and sensitivities | Fig. 4; Figs. S2–S3; Table S1 |
| 09 | `s09_vcix_sensitivity.py` | VCIx-only sensitivity | Fig. S1 |
| 10 | `s10_hfid_comparison.py` | HFID comparison | Fig. S4 |
| 11 | `s11_dual_condition_tables.py` | Quarterly combination table | Table S2 |
| 12 | `s12_export_event_maps.py` | 2010 and 2012 event maps | Fig. 2a–d |
| 13 | `s13_build_figures.py` | 31 figure panels and previews | Figs. 1–4 and S1–S5 |

## Repository layout

```text
config.yaml                 Analysis parameters and package-relative input patterns
run_all.py                  Dependency-ordered pipeline driver
code/                       Regional, climate, risk, sensitivity and figure analyses
scripts/prepare_config.py   Link an extracted ScienceDB archive to a local run
scripts/build_source_data.py Rebuild all 11 Source Data workbooks
scripts/verify_outputs.py   Compare fresh outputs with the archived references
scripts/verify_release.py   Static release and metadata checks
docs/                       Reproduction and environment guides
requirements.txt            Supported dependency ranges
requirements-tested.txt     Versions used in the final local verification
CITATION.cff                GitHub citation metadata
.zenodo.json                Zenodo archive metadata (takes precedence over CITATION.cff)
LICENSE                     MIT licence
```

## Verification

The ScienceDB archive supplies `reference_outputs/`, including regional tables, climate tests, AUC values, component/trend rasters and event maps. Tables are compared cell by cell (row counts and nonnumeric text exact; numeric values use relative tolerance 1e-6 and absolute tolerance 2e-6, with numeric-looking text normalized); rasters require identical shape, dtype, CRS, transform, finite values and NaN mask. Fig. 1d contains 479 zones, while the Fig. 1c quartile analysis contains 478 zones because GAEZ039 has fewer than ten paired years. Fig. 3 uses 8,327 complete observations and 3,431 shortfalls. The archived class-0 label `High Resilience` is normalized to the manuscript label `No suppressed years` before comparison.

## Citation

- Software: Qin, X., Wu, B., Zhang, M., Zeng, H., Yan, N. & Ahmed, S. (2026). *CroPI: Crop Production Index reproducibility code* (Version 1.0.0). Zenodo. DOI assigned to the corresponding GitHub release.
- Dataset: Qin, X., Wu, B., Zhang, M., Zeng, H., Yan, N. & Ahmed, S. (2026). *Global Crop Production Index (CroPI) and associated analysis data* (Version 1.0.0). Science Data Bank. https://doi.org/10.57760/sciencedb.01g2f.
- Manuscript: *A satellite crop production index reveals early signals of regional production shortfalls*, Nature Food.

Zenodo uses `.zenodo.json` for release archiving when both metadata files are present; GitHub uses `CITATION.cff` to display citation information. The two files are generated from the same author, version and licence record.
