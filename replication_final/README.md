# Replication code, Angelucci & Prat (2024), Problem Set 3

## Structure
- `run_replication.sh`: master script, raw data to all tables and figures
- `code/`: scripts; `output/`: results; `report/`: LaTeX source of the report; `build/`: intermediate files, created by the master script

The folder must sit inside the authors' package (openICPSR E195601V1), next to `code/`, `data/`, `hmodel/`, `bmodel/`, `results/`. The data are not included. Package files are never modified.

## Run (Python 3.11.4; about 20 minutes)
```
python -m venv venv && source venv/bin/activate
pip install -r replication_final/requirements.txt -f https://storage.googleapis.com/jax-releases/jax_releases.html
bash replication_final/run_replication.sh
```
jaxlib 0.4.14 is no longer on PyPI (hence `-f`); scipy >= 1.13 breaks jax 0.4.14 (hence the pin).

## Order and outputs
| Script | Purpose | Output |
|---|---|---|
| authors' cleaning + `01_prepare.py` | rebuild the dataset from raw files | `build/analysis_dataset_rebuilt.csv` |
| `04_check_data.py` | compare with the authors' cleaned file | `data_check.csv` |
| `02_estimate_table9.py` | Table 9, col. 1, re-estimated (also with `bridge_ids1.sav`) | `table9_col1_reestimated_*.csv` |
| `03_table9_inference.py` | corrected intervals, all columns | `table9_inference.csv`, `table9_corrected.tex`, `table9_checks.csv` |
| authors' `_2_baselineModel.py` | Figure 1A, Tables 3, 4, 5, 8 | `figure1A_full.jpg`, `other_tables_check.txt` |
| `05_figure1A.py` | Figure 1 of the report | `figure1A_compare.png/.csv` |
| `06_extension_ols_fe.py` | extension (OLS with respondent and statement fixed effects), OVB, robustness, sample flow, ratio of gaps to congruence | `extension_*`, `sample_flow.csv` |
| `07_report_tables.py` | Tables 1 and 2 of the report | `report_table1.tex`, `report_table2.tex` |

## Data cleaning
Done by the authors' scripts (`code/cleaning/`), run from the raw files in a copy with two changes (`01_prepare.py`): sorted file lists and only `bridge_ids3.sav`.
1. Each survey is brought into a common format; respondent and quiz data are merged (one row per respondent and statement); repeat respondents are linked; statement texts are harmonized.
2. Quizzes not shown or without all six statements are dropped.
3. Missing values: income code 97 ("Prefer not to say") and news interest code 5 ("Don't know").
4. Variables: dummies for age >= 52, income >= 60k, college, female, White, party, strong partisan, news interest ("Most of the time"), 3+ sources; news time in hours; standardized statement slant and congruence.
5. Main sample (in the estimation scripts): YouGov, federal quizzes, exactly three selections, no missing covariates. See `sample_flow.csv`.

## Notes
- The bootstrap (one week on 96 cores) is not re-run; we use the authors' 1,000 stored draws per column (`hmodel/main_sample/bootstrap_results.csv`).
- The cleaning script uses only the last of three bridge files. The published numbers require `bridge_ids3.sav`.
- Respondent ids depend on file order. They determine which simulated draws a respondent gets, so Figure 1A changes slightly after a rebuild. On the authors' own cleaned file it is byte-identical to theirs. We sort the file lists, so our run is the same on every machine.
- Compile the report: `report/report.tex` with pdfLaTeX (two runs). It is based on the course template and needs `report_table1.tex`, `report_table2.tex` and `figure1A_compare.png` from the same folder; script 07 copies them there.

## Original replication package

The original data and replication code by Angelucci and Prat (2024), *Is Journalistic Truth Dead? Measuring How Informed Voters Are about Political News*, are available at:

https://doi.org/10.3886/E195601V1

Download and extract the original package before running our replication scripts. Place the `replication_final` folder inside the extracted original package.
