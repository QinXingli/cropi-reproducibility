# Reproduction Guide

## 1. Inputs and environment

Download `CroPI_Global_Analysis_Data` from Science Data Bank. The archive contains `data/`, `reference_outputs/` and `source_data/`. Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For managed rasterio installations, see `docs/ENVIRONMENT.md` before running any raster operation.

## 2. Create a local configuration

```bash
python scripts/prepare_config.py \
  --science-db-dir /path/to/CroPI_Global_Analysis_Data \
  --output run_workspace/config.yaml
```

The generated configuration links the ScienceDB files by absolute path. Outputs are written to `run_workspace/outputs/`; no archived input is modified.

## 3. Run the pipeline

```bash
python run_all.py --config run_workspace/config.yaml
```

The driver runs s01, s02, s02b and s03–s13 in dependency order. Individual operations:

```bash
python run_all.py --config run_workspace/config.yaml --only s08
python run_all.py --config run_workspace/config.yaml --start s05
python code/s02_extract_annual_stats.py --config run_workspace/config.yaml
```

Steps 01/02 read the full raster archives and are the most time-intensive. Step 08 loads 21-year component stacks and can require several GB of RAM. Step 13 renders 31 panels as PDF, SVG and 600-dpi PNG plus preview composites. With `figures.use_reference_outputs: true`, it renders the published reference values; set it to `false` to render fresh outputs. The 11 Source Data workbooks are rebuilt separately with `scripts/build_source_data.py`.

Step 11 uses a seeded bootstrap for repeatability; point estimates and counts are exact, while bootstrap interval strings can differ in the last decimal from an unseeded historical run. Archived sensitivity CSVs use `High Resilience` for class 0; fresh outputs and the manuscript use `No suppressed years`. The comparison script normalizes this label.

## 4. Verify

```bash
python scripts/verify_outputs.py --config run_workspace/config.yaml
```

Tables are compared cell by cell: row counts and nonnumeric text must match. Numeric values use relative tolerance 1e-6 and absolute tolerance 2e-6 to accommodate float32 summation-order residuals; numeric-looking text such as `2` versus `2.0` is normalized before comparison. Rasters require identical shape, dtype, CRS, affine transform, finite values and NaN mask. The 11 Source Data workbooks must have the expected sheets and current sample definitions.

Headline checks:

| Item | Expected value |
|---|---|
| Annual Q4 CroPI–PAI r, 2005–2022 | country 0.218690 (149 units); province 0.271107 (2,388); GAEZ 0.362706 (479) |
| Progressive in-sample AUC | 0.561177 / 0.615981 / 0.656493 / 0.695462 (n = 8,566) |
| Cropland-area quartile medians, smallest / largest | 0.290228 / 0.377651; Welch P = 0.269052 |
| Fig. 1c / Fig. 1d zone counts | 478 quartile zones / 479 mapped zones |
| Overall shortfall frequency | 3,431 / 8,327 = 41.2033% |
| Q1 CroPI < 0.90 | 838 / 1,522 = 55.0591%; Wilson 95% interval 52.5504–57.5424%; lift 1.336279 |
| Q1 CroPI ≥ 1.00 | 1,835 / 4,903 = 37.4261%; lift 0.908327 |
| States of 1,522 low-Q1 observations | 340 persistent / 363 partial / 819 recovered |
| NH early < 0.90, near-normal weather | 50.4909% (n = 713) |
| NH early ≥ 1.05, near-normal / hot-dry | 30.7649% (n = 1,791) / 56.7485% (n = 326) |
| NH intermediate band | 42.7% near-normal vs 61.8% hot-dry; one-sided Fisher P = 0.0002 |
| SH early < 0.90 near-normal | 32.9787% |
| SH early ≥ 1.05 near-normal → hot-dry | 25.7282% → 56.9620% (n = 79) |
| Median suppressed-year frequency | 0.285714 |
| Component shares (60/40) | intensity 75.4493%; extent 11.3057%; mixed 12.1893%; no suppressed years 1.05575% |
| Trend classes among 485,965 classified pixels | improving 4.3744%; declining 3.7256%; stable 91.9000% |
| Declining composition / over-representation | intensity 58.2657% (0.772249); extent 25.1754% (2.226786); mixed 14.3386% (1.176329) |
| VCIx-only sensitivity (Q4 pooled r) | full 0.429 vs VCIx-only 0.332 |
| HFID within-country comparison | Spearman ρ = −0.046262; P = 0.427007; 297 paired deviations in 38 countries |
| Table S2 highest in-sample combination | 90.1% (n = 71; bootstrap 95% interval 83.1–95.8%; lift 2.19) |

## 5. Rebuild Source Data

```bash
python scripts/build_source_data.py \
  --science-db-dir /path/to/CroPI_Global_Analysis_Data \
  --output-dir run_workspace/source_data \
  --report run_workspace/source_data_report.json
```

The builder regenerates 11 workbooks from archived tables and rasters: Figs. 1–4, Supplementary Figs. S1–S5 and Supplementary Tables S1–S2. Fig. 1d supplements GAEZ039 from the complete indicator table without adding it to the 478-zone quartile analysis. Fig. 1c includes the Welch t statistic, degrees of freedom and P value. Fig. 3 metadata is computed from 8,327 complete observations and 3,431 shortfalls. Fig. 4 and Fig. S2 document 486,100 global valid pixels, 464,503 zone-assigned pixels and 21,597 valid pixels without a GAEZ zone. Fig. S2 includes all 486,100 paired pixel frequencies; Fig. S5 includes all 292 ROC coordinates. Table S2 includes the published top 20 and all 50 combinations. Office creator fields are emptied in every output workbook.

## 6. Integrity checks

From the extracted ScienceDB directory, verify every public file:

```bash
# macOS
shasum -a 256 -c MANIFEST.sha256
# Linux
sha256sum -c MANIFEST.sha256
```

`MANIFEST.sha256` contains relative filenames only. The release verification additionally checks ZIP CRCs, exact archive membership, workbook metadata, cover dimensions and cross-record metadata consistency.
