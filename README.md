# Hanwoo weight forecasting and low-weight screening: analysis code and aggregate results

Code, aggregate tables and figures for the article "Forecasting twelve-month weight and screening for low relative weight in Hanwoo cattle" (Seunghong Oh, ANCHOR Project Group, Konkuk University Glocal Campus).

The repository contains aggregate numerical results, input hashes, figures and analysis code. Individual animal records, animal identifiers, per-animal predictions and trained model weights are not included.

## Contents

| Folder | Contents |
|---|---|
| `tables/` | CSV tables behind every table and figure of the article, and the additional tables described below |
| `figures/` | Figures 1–4 of the article |
| `reproducibility/` | Analysis scripts, analysis plans and aggregate results (`results/`) |
| `docs/analysis_notes.md` | Additional methods, formatted versions of the additional tables and their notes |

## Article tables and figures

| Article item | File | Written by |
|---|---|---|
| Table 1 (cohort and fixed partitions) | `tables/table1_cohort.csv` | `reproducibility/recalculate_primary.py` |
| Table 2, primary models (ten-fold) | `tables/table2_forecasting_cv.csv` | `reproducibility/recalculate_primary.py` |
| Table 2, later-cohort column | `tables/forecast_all_partitions.csv` (partition `temporal`, condition `provided`) | `reproducibility/run_forecast_v2.py`, `reproducibility/forecast_v2.py` |
| Table 2, post hoc comparator rows | `tables/comparators_cv.csv`, `tables/comparators_extra_cv.csv`, `tables/comparators_all_partitions.csv`, `tables/comparators_extra_all_partitions.csv` | `reproducibility/comparators.py`, `reproducibility/comparators_extra.py` |
| Table 3, test-cohort rows | `tables/table3_screening.csv` | `reproducibility/recalculate_primary.py` |
| Table 3, training- and validation-cohort rows | `tables/screening_outcome_definition_sensitivity.csv` | `reproducibility/recalculate_primary.py` |
| Table 3, recalibrated rows and their intervals | `tables/screening_training_percentiles.csv`, `tables/screening_full_bootstrap.csv` | `reproducibility/screening_v2.py` |
| Table 4, summary rows | `tables/table4_external_checks.csv` | `reproducibility/external_checks.py` |
| Table 4, Hanwoo steer rows | `tables/external_hanwoo_steers.csv`, `tables/external_steers_extrapolation.csv` | `reproducibility/external_checks.py`, `reproducibility/recalculate_primary.py` |
| Table 4, Brahman rows | `tables/external_brahman_forecast.csv`, `tables/external_brahman_screening.csv` | `reproducibility/external_checks.py` |
| Figure 1 (study design) | `figures/Figure1.png`, `figures/Figure1.pdf` | `reproducibility/render_study_design_figure.py` (drawn from the counts in the Methods) |
| Figure 2 (ten-fold forecasting error) | `figures/Figure2.png`, `figures/Figure2.pdf` | `reproducibility/render_display_figures.py` from `tables/table2_forecasting_cv.csv` |
| Figure 3 (predictor definition and evaluation design) | `figures/Figure3.png`, `figures/Figure3.pdf` | `reproducibility/render_display_figures.py` from `tables/input_definition_cv.csv` and `tables/forecast_all_partitions.csv` |
| Figure 4 (screening precision, recall and F1) | `figures/Figure4.png`, `figures/Figure4.svg` | `reproducibility/recalculate_primary.py` (written there as `figure2_screening`) |

Figures 1–3 can be redrawn from the repository alone:

```text
python reproducibility/render_study_design_figure.py --out new_figures
python reproducibility/render_display_figures.py --tables tables --out new_figures
```

## Additional tables

| File | Supports |
|---|---|
| `tables/forecasting_by_fold.csv` | Results, "Forecasting comparison": fold-by-fold errors of every method |
| `tables/forecasting_fixed_split.csv` | Fixed-split forecasting comparison, including the neural models of the validation-recipe sensitivity |
| `tables/internal_validation_audit.csv` | Methods, "Forecasting inputs and training protocol": sex composition of every internal validation partition |
| `tables/neural_training_epochs.csv` | Methods, training protocol: epochs run and best epoch per fold |
| `tables/screening_calibration.csv` | Methods, "Retrospective low-weight outcome and screening rules": training references, validation positives, cutoffs and validation F1 |
| `tables/screening_outcome_definition_sensitivity.csv` | Results, "Dependence on outcome definition"; mean intervals among true positives |
| `tables/screening_training_percentiles.csv` | Training-anchored 10th, 20th and 30th percentile outcome definitions |
| `tables/screening_full_bootstrap.csv` | Full-procedure bootstrap intervals for the training-anchored 20th-percentile definition |
| `tables/screening_by_target_age.csv` | Screening by target-age group |
| `tables/checkpoint_ages.csv` | Methods, cohort description: actual measurement ages at the nominal checkpoints |
| `tables/temporal_cohort_split.csv` | Methods, "Temporal and input-definition checks": later-cohort partition |
| `tables/input_definition_cv.csv` | Results, "Temporal and predictor sensitivity": ten-fold errors under four predictor definitions (Figure 3a) |
| `tables/forecast_all_partitions.csv` | Every method, predictor definition and partition, including the later-cohort test with intervals (Figure 3b) |
| `tables/forecast_by_sex.csv`, `tables/forecast_by_target_age.csv` | Frozen predictions by recorded sex code and by target-age group |
| `tables/external_steers_extrapolation.csv` | Methods, "Additional public growth data": two-measurement extrapolation |
| `tables/external_hanwoo_steers.csv` | Results, "External data checks": frozen regressions and extrapolation in the public Hanwoo steer tables |
| `tables/external_brahman_forecast.csv` | Results, "External data checks": frozen and refitted regressions in the Brahman table |
| `tables/external_brahman_screening.csv` | Results, "External data checks": six-month screening thresholds in the Brahman table |
| `tables/comparators_cv.csv`, `tables/comparators_extra_cv.csv` | Ten-fold errors of the six post hoc comparators |
| `tables/comparators_all_partitions.csv`, `tables/comparators_extra_all_partitions.csv` | Comparator errors for every partition, including the later-cohort test |

`docs/analysis_notes.md` gives the notes that accompany these tables, the sensitivity analysis of the neural validation recipe, and the software and provenance details.

## Data sources

The primary input is the Korea Agrofood Data Exchange (KADX) catalogue entry "Hanwoo individual growth information" (dataset 897a24e0-fb58-11ec-af44-31a2f190fd25, https://kadx.co.kr/opmk/frn/pmumkproductDetail/897a24e0-fb58-11ec-af44-31a2f190fd25/5). The catalogue page states no licence that permits redistribution, so the records are not included here. The local file was matched to the catalogue by column order, the displayed sample rows and file size (`reproducibility/results/provenance/verification_summary.json`); the catalogue field names in the provenance files are given in the original Korean. Researchers who wish to rerun the full analysis need their own authorised copy of the source records from KADX or the named distributor.

The auxiliary Hanwoo steer tables come from the public repository `adatalab/hanwoo` at commit `300d056dbe4c40ce26071ca432c1e9554d38231a`. The Brahman table is the S1 Datafile of Crispim et al., PLoS ONE 10, e0139906 (2015), published under a CC BY 4.0 licence. Neither is redistributed here.

## Reproducing the analyses

The aggregate CSV and JSON files provide the numerical results underlying the reported tables and figures. Refitting models and checking individual predictions require the source records in addition to the scripts.

- `protocol_frozen.json`: analysis plan for the post hoc sensitivity analyses, written before those results were computed.
- `run_forecast_v2.py`, `forecast_v2.py`: four predictor definitions × eleven partitions × two neural models (88 fits) and the statistical baselines on the same partitions.
- `screening_v2.py`: training-anchored 10/20/30% outcome definitions, validation recalibration, the 2,000-replicate full-procedure bootstrap and the target-age subset.
- `recalculate_primary.py`: primary screening analysis, conditional bootstrap, extrapolation check on the auxiliary public tables and the corresponding figures. `--out` must be a new empty folder.
- `external_checks.py`: reduced-input regressions and six-month screening thresholds frozen from the primary cohort, applied to the public Hanwoo steer tables and the public Brahman table. `external_checks_plan.md` is the plan written before these results.
- `comparators.py`: gradient-boosted trees, a random forest and a linear mixed-effects growth model on the partitions of the primary comparison. `comparators_plan.md` is the plan written before these results. Requires `forecast_v2.py` in the same folder.
- `comparators_extra.py`: XGBoost, LightGBM and TabPFN on the same partitions, run in a separate environment whose versions are recorded in `results/comparators/comparators_extra_summary.json`. `comparators_plan_addendum.md` is the plan written before these results.
- `audit_inputs_v2.py`: checks of input definitions, temporal separation and target-field mutation.

Example commands where the source records are available (replace DATA and HANWOO_ROOT with the data path and project root; all output paths must be new):

```text
python reproducibility/run_forecast_v2.py --data DATA --out NEW_AGGREGATE_DIR --private PRIVATE_DIR
python reproducibility/screening_v2.py --root HANWOO_ROOT --out NEW_SCREENING_DIR
python reproducibility/recalculate_primary.py --hanwoo-root HANWOO_ROOT --out NEW_EMPTY_DIR
```

Script and folder names containing `v2` or `archive_v1` are file identifiers kept so that the paths recorded in the result files remain valid.

## Software

Neural models were fitted with Python 3.11.15, TensorFlow 2.20.0 and Keras 3.15.1 on a CPU; versions are recorded in the partition JSON files under `reproducibility/results/forecast/`. The statistical analyses used Python 3.11.9 with the versions listed in `requirements.txt` (`reproducibility/results/archive_v1/recalculation_summary.json`). XGBoost, LightGBM and TabPFN were run in a separate Linux environment recorded in `reproducibility/results/comparators/comparators_extra_summary.json`. A different CPU or library version may not reproduce every digit.

## Licence

Code and aggregate tables are released under the MIT License (see `LICENSE`). The licence does not cover the source records, which are not part of this repository.
