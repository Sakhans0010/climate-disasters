# Climate signal or reporting artefact? Global disaster records, 1901–2021

This repository holds the analysis code for my MSc Data Science thesis at the University of the West of England, Bristol (submitted January 2025, revised November 2026).

Between the 1950s and the 2000s, recorded climate-related disasters rose about thirteen-fold and geophysical disasters about four-fold, over the same period in which global temperatures rose. A simple regression of yearly disaster counts on temperature gives an R² of 0.79, which was the headline result of the original thesis. The revised work asks how much of that rise reflects a changing climate and how much reflects better reporting. It does so with count models that control for time, regression with ARIMA errors, and a negative control: geophysical disasters such as earthquakes, which temperature cannot cause but which are subject to the same improvements in reporting. Country-level warming maps, spatial statistics and panel models extend the analysis below the global scale.

**Status.** The pipeline is being rebuilt step by step. Steps 01 to 09 are complete; the table under *Running the pipeline* shows what follows.

## Setting up

You need Python 3.11 or later. From the repository root, create a virtual environment and install the pinned dependencies and the project package:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins the packages the code imports directly, while `requirements-lock.txt` pins every installed package including their dependencies, as last tested with Python 3.13, so `pip install -r requirements-lock.txt` reproduces that environment exactly.

The editable install (`pip install -e .`) makes the `climate_disasters` package importable from every script and notebook without path workarounds. In VS Code, open the folder and accept the recommended extensions; the interpreter, test runner and formatter are already configured in `.vscode/`.

## Getting the data

The raw data cannot all be redistributed, so `data/raw/` is empty in the public repository. [`data/README.md`](data/README.md) lists each source, where to download it and the file name the pipeline expects.

## Running the pipeline

Each step is a script in `scripts/`, run from the repository root in numerical order. Each one reads only from `data/raw/` or the output of earlier steps, so any step can be rerun on its own.

| Step | Script | Produces | Status |
| --- | --- | --- | --- |
| 01 | `01_load_emdat.py` | `data/interim/emdat_events.csv`: tidy, validated EM-DAT country-events | Done |
| 02 | `02_harmonise_countries.py` | `data/interim/emdat_events_harmonised.csv`: consistent country codes across historical borders | Done |
| 03 | `03_aggregate.py` | `data/processed/`: yearly and country-year counts by disaster group | Done |
| 04 | `04_join_covariates.py` | `data/processed/global_analysis.csv` and `country_year_analysis.csv`: counts joined to NOAA anomalies, CCKP country temperatures and population | Done |
| 05 | `05_data_report.py` | `reports/data_report.md` and `reports/figures/`: data-quality report and Chapter 3 figures | Done |
| 06 | `06_diagnostics.py` | `reports/diagnostics_report.md` and Figures 4.1-4.2: diagnostics of the 2025 baseline regression | Done |
| 07 | `07_global_models.py` | `data/processed/global_model_estimates.csv`, `reports/global_models_report.md` and Figures 5.1-5.2: corrected global models for RQ1 and RQ2 | Done |
| 08 | `08_country_warming.py` | `data/processed/country_warming.csv`, `reports/country_warming_report.md` and Figures 5.3-5.4: country warming and its spatial clustering (first half of RQ3) | Done |
| 09 | `09_panel_models.py` | `data/processed/panel_estimates.csv`, `reports/panel_report.md` and Figure 5.5: country-year Poisson models with country and year fixed effects (second half of RQ3) | Done |

```bash
python scripts/01_load_emdat.py
python scripts/02_harmonise_countries.py
python scripts/03_aggregate.py
python scripts/04_join_covariates.py
python scripts/05_data_report.py
python scripts/06_diagnostics.py
python scripts/07_global_models.py
python scripts/08_country_warming.py
python scripts/09_panel_models.py
```

## Tests

```bash
pytest
```

The unit tests use small synthetic tables, so they run without the restricted data. Tests against the real files run automatically when those files are present locally and are skipped otherwise.

## Repository layout

```text
src/climate_disasters/   reusable functions, one module per data source or method
scripts/                 numbered pipeline steps; thin wrappers around the package
tests/                   unit and integration tests
data/                    raw, interim, processed and reference data (see data/README.md)
reports/                 generated reports and the figures used in the thesis
notebooks/               exploration only; nothing in the thesis depends on a notebook
archive/original_2025/   the code as submitted in January 2025, kept unchanged
```

## The original 2025 code

`archive/original_2025/` preserves the notebooks behind the assessed thesis. The rebuilt pipeline reproduces its yearly disaster counts and its regression exactly, and the thesis explains where and why the revised analysis departs from it.

## Licence

The code is released under the MIT licence. The data remain under the terms of their providers.
