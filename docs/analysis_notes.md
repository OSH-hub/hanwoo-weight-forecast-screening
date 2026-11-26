# Analysis notes

Additional methods, tables and notes for "Forecasting twelve-month weight and screening for low relative weight in Hanwoo cattle". Each table below is also provided as a CSV file in `tables/`; the heading names the file.

## Additional methods

The analysis unit is one unique animal. The initial 612 records contained one duplicate identifier, yielding 611 after retaining the first record. No identifiers are reproduced here. Fixed training, validation and test partitions contain 427, 92 and 92 animals and have zero pairwise identifier intersections. Forecasting uses the full deduplicated cohort, while screening uses the fixed partitions. Model-independent screening can be reproduced without installing TensorFlow.

Primary neural models were fitted with TensorFlow 2.20.0 in an isolated environment after verifying the source CSV SHA-256 against the input manifest. The primary and validation-recipe sensitivity analyses use the same shuffled ten-fold outer partition (see "Sensitivity to the neural validation recipe"). Internal validation uses sex-stratified random sampling, all standardisers are fitted only on internal training records, and the positional embedding is registered as a trainable layer. Neural weights are selected on internal validation mean squared error.

The four non-neural benchmarks use exactly the same internal training/validation/test partitions as the neural evaluation. Ridge penalty selection uses validation MAPE; ordinary least squares has no tuned penalty. No method is refitted on internal validation records before outer testing. Sex mean and recent-growth forecasts are also calculated from internal training references. The regression design matrix represents sex categorically, whereas the neural sequence uses fixed ordinal sex encoding. Neural architectures and hyperparameters were fixed at the configurations specified in the Methods of the article.

The bootstrap fixes the observed positive and negative counts, so its conditional 95% intervals describe test-sample variability at the observed prevalence. Zero-denominator precision and F1 are set to zero. The empirical lower-quantile rule sometimes has no true positive in a bootstrap resample; the implementation then assigns its measurement interval a numerical value of zero. These entries represent empty true-positive sets and are excluded from interpretation as timing estimates. The principal relative-deviation intervals are based on 13 and 12 true-positive animals.

## Sensitivity to the neural validation recipe

A validation-recipe sensitivity analysis used the last 20% of sorted outer-training indices for validation and fitted scalers to the complete outer training partition. This recipe, labelled "earlier recipe" in the tables, yielded internal validation sets containing F- and M-coded animals only and used their values during scaling; outer test animals remained excluded. The primary recipe uses sex-stratified internal validation, training-only scaling and an explicitly registered trainable positional embedding for the Transformer. The comparison therefore evaluates the combined effects of these configuration differences.

The last-index validation recipe had MAPEs of 3.535 ± 0.411% for the LSTM and 2.858 ± 0.278% for the Transformer. The main analysis uses the sex-stratified recipe, whose internal validation represents all three sex groups and whose scalers use internal training animals only. Fixed-split neural MAPEs from the earlier recipe were 3.153% and 3.246%, respectively (`tables/forecasting_fixed_split.csv`), describing the fixed-partition performance of that recipe.

## Forecasting MAPE by outer fold (`tables/forecasting_by_fold.csv`)

Values are percentages. Full MAPE, RMSE, MAE and R² values for every method and fold, including the earlier neural evaluations, are supplied in `tables/forecasting_by_fold.csv`. The ten rows describe folds with overlapping training sets.

| Fold | Sex mean | Recent growth extrapolation | Linear regression | Ridge regression | LSTM | Transformer |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 9.373 | 3.572 | 2.469 | 2.469 | 3.223 | 2.720 |
| 2 | 10.408 | 4.575 | 2.644 | 2.645 | 3.087 | 2.680 |
| 3 | 9.002 | 4.232 | 2.708 | 2.708 | 3.129 | 2.602 |
| 4 | 9.428 | 3.647 | 2.304 | 2.317 | 2.771 | 2.371 |
| 5 | 7.784 | 4.330 | 2.838 | 2.838 | 3.006 | 2.760 |
| 6 | 10.137 | 3.876 | 3.123 | 3.123 | 3.714 | 3.198 |
| 7 | 9.233 | 3.799 | 2.130 | 2.152 | 2.257 | 2.079 |
| 8 | 8.199 | 3.991 | 2.721 | 2.721 | 3.103 | 2.902 |
| 9 | 9.484 | 3.980 | 2.723 | 2.705 | 3.281 | 2.905 |
| 10 | 10.474 | 3.703 | 2.509 | 2.517 | 3.300 | 2.702 |

## Fixed-split forecasting comparison (`tables/forecasting_fixed_split.csv`)

Linear, ridge, sex-mean and recent-growth baselines were fitted to 427 training animals; ridge used the separate 92-animal validation set. All were evaluated on the same 92 test animals as the earlier-recipe neural models. Neural values in this table are those fixed-split trained models, not the primary cross-validation fits. Their scaling used the fixed training set only. Ridge penalty selected in this split: 1.

| Model | MAPE (%) | RMSE (kg) | MAE (kg) | R² |
| --- | --- | --- | --- | --- |
| Sex mean | 7.635 | 39.532 | 28.999 | 0.432 |
| Linear regression | 2.741 | 14.539 | 10.107 | 0.923 |
| Ridge regression | 2.729 | 14.497 | 10.065 | 0.924 |
| Recent growth extrapolation | 4.277 | 19.891 | 15.568 | 0.856 |
| LSTM (earlier recipe) | 3.153 | 18.051 | 11.955 | 0.882 |
| Transformer (earlier recipe) | 3.246 | 16.688 | 12.112 | 0.899 |

## Internal validation partition audit (`tables/internal_validation_audit.csv`)

F, M and N are the sex codes as recorded and denote female, male and neutered animals; the official metadata do not state these definitions. The primary internal validation includes every sex group; the earlier last-index validation contained no N-coded animals in all ten folds. The earlier scalers were fitted to outer training records including internal validation, but not outer test animals.

| Fold | Training n | Validation n | Validation F/M/N | Earlier-recipe validation N |
| --- | --- | --- | --- | --- |
| 1 | 439 | 110 | 50/38/22 | 0 |
| 2 | 440 | 110 | 51/36/23 | 0 |
| 3 | 440 | 110 | 51/37/22 | 0 |
| 4 | 440 | 110 | 52/35/23 | 0 |
| 5 | 440 | 110 | 51/37/22 | 0 |
| 6 | 440 | 110 | 50/36/24 | 0 |
| 7 | 440 | 110 | 50/36/24 | 0 |
| 8 | 440 | 110 | 50/37/23 | 0 |
| 9 | 440 | 110 | 50/37/23 | 0 |
| 10 | 440 | 110 | 51/37/22 | 0 |

## Screening calibration (`tables/screening_calibration.csv`)

All weights and empirical cutoffs are in kilograms. Empirical cutoffs apply to the deviation from the training sex-specific median. Relative-deviation cutoffs are 0.950 at six months and 0.905 at nine months; validation F1 values are 0.640 and 0.811. There are 20 validation positives in total. Every sex has at least two validation positives, so the pooled or singleton fallbacks are unused.

| Checkpoint | Sex | Validation positives | Training mean | Training median | Empirical cutoff |
| --- | --- | --- | --- | --- | --- |
| 6 months | F | 9 | 183.3 | 185.0 | -45.8 |
| 6 months | M | 7 | 210.1 | 210.0 | -53.1 |
| 6 months | N | 4 | 210.1 | 207.0 | -38.8 |
| 9 months | F | 9 | 274.1 | 273.5 | -50.3 |
| 9 months | M | 7 | 315.7 | 316.5 | -65.5 |
| 9 months | N | 4 | 322.6 | 320.5 | -54.5 |

## Sensitivity to the low-weight definition (`tables/screening_outcome_definition_sensitivity.csv`)

For test, train and validation reference rows, the original screening flags remain fixed and only the sex-specific twelve-month thresholds change. The training-recalibrated rows instead use training-derived outcome thresholds for both validation and test, with thresholds retuned on validation data. The new θ values are 0.865 and 0.890 at six and nine months. Each row describes a distinct outcome-definition scenario for the same test animals. The mean true-positive measurement interval changes when the set of true-positive animals changes.

| Checkpoint | Outcome reference | Positive n | Precision | Recall | F1 | TP interval (days) |
| --- | --- | --- | --- | --- | --- | --- |
| 6 months | test | 20 | 0.448 | 0.650 | 0.531 | 167.4 |
| 6 months | train | 10 | 0.345 | 1.000 | 0.513 | 166.8 |
| 6 months | validation | 14 | 0.414 | 0.857 | 0.558 | 168.5 |
| 6 months | training, recalibrated | 10 | 0.562 | 0.900 | 0.692 | 166.6 |
| 9 months | test | 20 | 0.923 | 0.600 | 0.727 | 80.8 |
| 9 months | train | 10 | 0.692 | 0.900 | 0.783 | 78.6 |
| 9 months | validation | 14 | 0.769 | 0.714 | 0.741 | 81.7 |
| 9 months | training, recalibrated | 10 | 0.667 | 0.800 | 0.727 | 80.1 |

Training-derived twelve-month weight thresholds are 295.1, 355.5 and 358.9 kg for F, M and N, respectively. Validation-derived thresholds are 297.1, 354.0 and 395.8 kg. Test-derived thresholds are 303.8, 368.0 and 391.4 kg. Using the training thresholds yields ten positives, or 10.9% of the test cohort; validation thresholds yield fourteen, or 15.2%. The all-positive F1 of 0.357 in the principal analysis corresponds to the prevalence of twenty positives among the test animals.

## Two-measurement extrapolation in public longitudinal data (`tables/external_steers_extrapolation.csv`)

`weight_ku1` contains 16 animal codes with six observations per code; `weight_ku2` has 59 codes but 60 treatment–code combinations with thirteen observations per combination. One ambiguous code in the second table spans two treatments; both of its trajectories were excluded. The two missing weights in the second table were not imputed. The original repository describes both as Hanwoo steer body weights from the Konkuk University farm and identifies unshrunk weight in kilograms. The observations span 7.4–16.1 and 5.38–27.51 months, respectively. These tables describe feeding-experiment cohorts indexed by measurement age.

For each animal, we selected the final two available measurements no later than ten months, requiring the later measurement to be at least eight months. We predicted the observed measurement nearest twelve months within eleven to thirteen months by straight-line extrapolation from the two earlier observations. All selection windows were fixed before inspecting errors. This leaves 15 and 31 evaluable trajectories; the remaining animals lack measurements satisfying those windows. The mean first/second/target ages were 8.37/9.56/12.43 and 7.45/9.50/11.90 months, respectively. The two-measurement extrapolation results are reported separately for each study. `tables/external_hanwoo_steers.csv` evaluates a reduced-input regression with coefficients frozen from the primary cohort on the same trajectories.

| Dataset | Codes | Evaluable n | MAPE (%) | RMSE (kg) | MAE (kg) | R² |
| --- | --- | --- | --- | --- | --- | --- |
| weight_ku1 | 16 | 15 | 11.70 | 40.86 | 35.81 | -1.524 |
| weight_ku2 | 59 | 31 | 4.72 | 23.71 | 17.63 | 0.545 |

A further public table contains Brahman weights at birth, six, twelve, fifteen, eighteen and twenty-four months (Crispim et al., PLoS ONE 10, e0139906, 2015). the tables `tables/external_brahman_forecast.csv` and `tables/external_brahman_screening.csv` report the reduced-input transfer checks using this table. A 1,255-animal subset with all six recorded weights provides a complete-case sensitivity sample; its inclusion rule is defined here independently of the source study's selection criteria. The analysed cohorts consist solely of the linked longitudinal weight records described above.

## Neural training duration in epochs (`tables/neural_training_epochs.csv`)

Maximum allowed epochs were 300 for the LSTM and 400 for the Transformer. Early stopping restored the weights of the minimum validation-loss epoch. The per-fold JSON files record runtime, parameter count, seed, software versions, input checksum and aggregate evaluation metrics. CPU runtime documents the specified execution environment and training configuration.

| Fold | LSTM epochs | LSTM best epoch | Transformer epochs | Transformer best epoch |
| --- | --- | --- | --- | --- |
| 1 | 102 | 72 | 146 | 106 |
| 2 | 111 | 81 | 104 | 64 |
| 3 | 155 | 125 | 122 | 82 |
| 4 | 103 | 73 | 154 | 114 |
| 5 | 154 | 124 | 122 | 82 |
| 6 | 121 | 91 | 87 | 47 |
| 7 | 90 | 60 | 214 | 174 |
| 8 | 110 | 80 | 97 | 57 |
| 9 | 95 | 65 | 87 | 47 |
| 10 | 108 | 78 | 102 | 62 |

## Software and provenance

The local statistical recalculation used Python 3.11.9, NumPy 2.4.6, pandas 3.0.6, SciPy 1.17.1, scikit-learn 1.9.0, statsmodels 0.15.0 and Matplotlib 3.11.0. Neural software versions are recorded per fold. The code and aggregate outputs are included in `reproducibility/`; raw records, identifiers and trained models containing original individual data are not included. The input manifest records relative filenames, SHA-256 checksums and sizes. The package supplies aggregate CSV/JSON tables and the plotted figure files for numerical inspection. The included scripts support model refitting and individual-prediction checks when run with an authorised copy of the source records.

The public Hanwoo repository is `adatalab/hanwoo` on GitHub at commit 300d056dbe4c40ce26071ca432c1e9554d38231a. Its repository-level licence is GPL-2; no separate dataset-specific licence was found in the downloaded documentation. Original public source files are preserved in the research workspace and not republished here.

## Additional analysis protocol and source audit

The post hoc sensitivity analyses followed a plan written on 26 October 2026 before their results were computed that day; its timestamped JSON is included in the reproducibility directory. All four predictor conditions and all eleven partitions are reported. Aggregate results of the primary ten-fold analysis are provided in `reproducibility/results/archive_v1/`. The supplied-gain ten-fold condition corresponds to the primary comparison of the article, and the remaining conditions quantify sensitivity to predictor definition.

The official KADX sample matched all 21 column names and all 189 values in nine nonempty sample rows after numeric normalisation; the catalogue and local input sizes both equal 84,137 bytes. The aggregate hash comparison is recorded without individual records in `reproducibility/results/provenance/verification_summary.json`. The catalogue names the Jeollabuk-do Animal Hygiene Laboratory Livestock Experiment Station as supplier and Wiselake as distributor. It does not document farm count, the definitions of the F/M/N codes (female, male and neutered), gain formulas, animal-care approvals or a Creative Commons licence. The local file suffix is not a measurement year. Primary birth years are 2013–2021 and target-measurement years 2014–2022.

The supplied weaning and nine-month daily gains matched adjacent observed weight change divided by elapsed days within 0.005 kg/day in 611/611 records. The six-month field matched in 187/611, with mean absolute discrepancy 0.03546 kg/day and maximum discrepancy 0.24146 kg/day. The input-field audit found no direct use of any twelve-month field. The three recalculated gains use only preceding observations; no source-provided adjusted-weight field is used. Actual earlier ages add one channel to the neural sequence and three columns to regression. The six-channel counts are 136,065 LSTM parameters and 9,985 Transformer parameters; seven-channel counts are recorded in each run JSON. Zero gain channels retain the six-channel parameter counts, whereas the age condition adds a channel; these input configurations define the compared sensitivity scenarios.

## Temporal cohort and dates (`tables/temporal_cohort_split.csv`)

All split decisions use birth year. Model selection uses the 2020 birth cohort; its latest outcome date precedes every test nine-month input date. The cohort is still drawn from the same data source.

| Role | Birth years | Animals | F / M / N |
| --- | --- | --- | --- |
| Training | 2013–2019 | 445 | 205 / 113 / 127 |
| Validation | 2020 | 123 | 54 / 69 / 0 |
| Test | 2021 | 43 | 22 / 21 / 0 |

Birth-year counts from 2013 through 2021 are 23, 56, 40, 93, 88, 104, 41, 123 and 43. Target dates are in the following calendar year. The latest validation outcome is 9 September 2021; the earliest test nine-month input is 21 December 2021. Target ages have minimum, median and maximum 311, 364 and 409 days; 26, 574 and 11 animals fall below 335, within 335–395 and above 395 days, respectively.

## Input-definition sensitivity across the same ten folds (`tables/input_definition_cv.csv`)

MAPE is fold mean ± sample standard deviation. Every fitted method uses the same internal training and validation animals within a fold.

| Input condition | Linear | Ridge | LSTM | Transformer |
| --- | --- | --- | --- | --- |
| Supplied gains | 2.617 ± 0.280 | 2.619 ± 0.273 | 3.087 ± 0.379 | 2.692 ± 0.305 |
| Gains removed | 2.853 ± 0.257 | 2.857 ± 0.259 | 3.611 ± 0.366 | 2.971 ± 0.343 |
| Recomputed gains | 2.599 ± 0.282 | 2.598 ± 0.280 | 3.075 ± 0.355 | 2.629 ± 0.362 |
| Recomputed gains + age | 2.607 ± 0.274 | 2.602 ± 0.269 | 3.077 ± 0.375 | 2.664 ± 0.329 |

Full RMSE, MAE and R² values, including the sex-code mean and recent-growth baselines, are in `input_definition_cv.csv`. The repeated baseline entries describe the same predictions under all four input conditions.

## Temporal test across input conditions (`tables/forecast_all_partitions.csv`)

MAPE (%) and conditional 95% percentile intervals from 2,000 resamples within the F- and M-coded test animals, conditional on the fitted models.

| Input condition | Model | MAPE | 95% interval | RMSE (kg) |
| --- | --- | --- | --- | --- |
| Supplied gains | Linear regression | 2.138 | 1.646–2.641 | 9.939 |
| Supplied gains | Ridge regression | 2.069 | 1.568–2.610 | 10.045 |
| Supplied gains | LSTM | 2.623 | 2.129–3.132 | 11.971 |
| Supplied gains | Transformer | 2.465 | 1.983–2.988 | 11.186 |
| Gains removed | Linear regression | 2.074 | 1.634–2.544 | 9.406 |
| Gains removed | Ridge regression | 2.069 | 1.630–2.539 | 9.402 |
| Gains removed | LSTM | 2.590 | 2.031–3.145 | 11.969 |
| Gains removed | Transformer | 2.316 | 1.878–2.757 | 10.227 |
| Recomputed gains | Linear regression | 2.054 | 1.572–2.577 | 9.783 |
| Recomputed gains | Ridge regression | 1.950 | 1.469–2.477 | 9.610 |
| Recomputed gains | LSTM | 2.193 | 1.699–2.716 | 10.483 |
| Recomputed gains | Transformer | 2.489 | 1.947–3.075 | 11.944 |
| Recomputed gains + age | Linear regression | 2.089 | 1.601–2.613 | 9.880 |
| Recomputed gains + age | Ridge regression | 1.961 | 1.490–2.464 | 9.452 |
| Recomputed gains + age | LSTM | 2.441 | 1.946–2.981 | 11.387 |
| Recomputed gains + age | Transformer | 1.851 | 1.455–2.270 | 8.393 |

The effect of earlier-age information on error varied across the configured models. Frozen-prediction results by target-age group and by recorded sex code are supplied as `forecast_by_target_age.csv` and `forecast_by_sex.csv`. For supplied-gain predictions pooled across the outer folds, linear-regression MAPE was 2.857%, 2.597% and 3.078% below 335 days (n = 26), at 335–395 days (n = 574) and above 395 days (n = 11), respectively; corresponding Transformer values were 3.243%, 2.661% and 3.015%. These pooled animal-level errors complement the unweighted fold averages in `tables/input_definition_cv.csv` and describe the observed target-age and sex subgroups.

## Training-anchored outcome percentiles (`tables/screening_training_percentiles.csv`)

Training sex-code means define relative deviation. For each percentile, training-derived outcome cutoffs are used both to label validation animals and to evaluate test animals. θ is newly selected on validation F1 and then frozen. The same test animals recur across rows.

| Checkpoint | Percentile | Positive n | θ | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 6 months | 10% | 5 | 0.775 | 0.600 | 0.600 | 0.600 |
| 6 months | 20% | 10 | 0.865 | 0.562 | 0.900 | 0.692 |
| 6 months | 30% | 18 | 0.875 | 0.579 | 0.611 | 0.595 |
| 9 months | 10% | 5 | 0.850 | 0.444 | 0.800 | 0.571 |
| 9 months | 20% | 10 | 0.890 | 0.667 | 0.800 | 0.727 |
| 9 months | 30% | 18 | 0.945 | 0.636 | 0.778 | 0.700 |

## Full screening recalibration bootstrap (`tables/screening_full_bootstrap.csv`)

Each of 2,000 replicates resamples training, validation and test animals separately within sex code. Training means and sex-code-specific 20th percentiles are recomputed; θ is reselected on resampled validation animals; the resampled test endpoint uses the bootstrap training percentiles. Test positive counts therefore vary. Intervals are empirical percentile summaries of the complete resampling and threshold-selection procedure. A zero denominator produces metric zero.

| Checkpoint | F1 point | F1 95% interval | Precision interval | Recall interval |
| --- | --- | --- | --- | --- |
| 6 months | 0.692 | 0.000–0.815 | 0.000–1.000 | 0.000–1.000 |
| 9 months | 0.727 | 0.429–0.941 | 0.333–1.000 | 0.467–1.000 |

No bootstrap replicate had zero test-positive animals; the central 95% interval of positive counts was 4–16 for both checkpoints. The resampling evaluates within-source variability at the recorded sex composition. For frozen primary flags and target ages restricted to 335–395 days, 87 test animals contained 17 positives: six-month TP/FP/FN/TN = 10/14/7/56 and nine-month = 9/1/8/69. The primary thresholds were not recalibrated within this age subset.

## Frozen reduced-input regression in public Hanwoo steer trajectories (`tables/external_hanwoo_steers.csv`)

The frozen model is ordinary least squares fitted to all 611 primary animals: twelve-month weight = 41.82 + 1.1318 × nine-month weight + 34.64 × daily gain (kg/day) + 0.5550 × forecast interval (days) − 0.3087 × age at the nine-month weighing (days). Its ten-fold MAPE in the primary cohort is 3.06 ± 0.27%. The M-coded model uses the same specification fitted to 203 animals. Primary-cohort predictor ranges are 199.5–442.5 kg, 0.46–1.84 kg/day, 61–106 days and 248–328 days. Four of 15 animals in `weight_ku1` and eight of 31 in `weight_ku2` have at least one input outside these ranges (weight 2 and gain 3 in the first table; forecast interval 8 in the second). Evaluable animals are those of `tables/external_steers_extrapolation.csv`. Mean error is prediction minus observation. Intervals are 95% percentile intervals from 2,000 resamples of animals and condition on the frozen coefficients. The pooled rows combine two feeding experiments and are descriptive.

| Dataset | Model | n | MAPE (%) (95% interval) | RMSE (kg) | MAE (kg) | Mean error (kg) | R² |
| --- | --- | --- | --- | --- | --- | --- | --- |
| weight_ku1 | Frozen regression, all animals | 15 | 8.51 (5.15–11.95) | 32.90 | 25.91 | −23.9 | −0.637 |
| weight_ku1 | Frozen regression, M-coded only | 15 | 7.38 (4.93–10.28) | 25.23 | 21.40 | +19.2 | 0.037 |
| weight_ku1 | Straight-line extrapolation | 15 | 11.70 (8.69–15.03) | 40.86 | 35.81 | −15.6 | −1.524 |
| weight_ku2 | Frozen regression, all animals | 31 | 4.11 (3.16–5.20) | 18.65 | 15.17 | −3.8 | 0.719 |
| weight_ku2 | Frozen regression, M-coded only | 31 | 3.61 (2.60–4.78) | 17.86 | 13.65 | +11.3 | 0.742 |
| weight_ku2 | Straight-line extrapolation | 31 | 4.72 (3.37–6.17) | 23.71 | 17.63 | +3.6 | 0.545 |
| Pooled | Frozen regression, all animals | 46 | 5.55 (4.21–6.99) | 24.24 | 18.67 | −10.3 | 0.741 |
| Pooled | Frozen regression, M-coded only | 46 | 4.84 (3.70–6.11) | 20.56 | 16.18 | +13.8 | 0.813 |
| Pooled | Straight-line extrapolation | 46 | 6.99 (5.32–8.79) | 30.39 | 23.56 | −2.7 | 0.592 |

## Forecasting in the public Brahman table (`tables/external_brahman_forecast.csv`)

The sample is 1,303 of 1,642 Brahman-coded animals with birth, six-month and twelve-month weights, in 24 contemporary groups at three locations (BE 640, SL 470, TK 193 animals). Mean ± SD weights are 35.1 ± 5.6, 205.9 ± 33.9 and 249.6 ± 35.0 kg; the corresponding primary-cohort values are 29.0 ± 4.1, 199.0 ± 33.3 and 367.5 ± 56.6 kg. The frozen model is twelve-month weight = 47.21 + 2.4840 × birth weight + 1.2470 × six-month weight, fitted to the 611 primary animals (ten-fold MAPE 6.88 ± 0.31%). Applied unchanged, its mean error is +141.5 kg (95% interval 139.7–143.3) and the regression of observed on predicted weight has slope 0.55 and intercept 34.6 kg; 15 animals have a six-month weight outside the primary-cohort range. Cross-validated rows are fold mean ± sample standard deviation for MAPE and fold means otherwise. The 1,255-animal rows use the candidate subset with all six recorded weights. Sex and weighing dates are not available in this table.

| Analysis | n | MAPE (%) | RMSE (kg) | MAE (kg) | R² |
| --- | --- | --- | --- | --- | --- |
| Frozen primary-cohort regression, applied unchanged | 1,303 | 57.84 (57.00–58.69) | 144.95 | 141.47 | −16.152 |
| Ten-fold, contemporary-group mean | 1,303 | 10.26 ± 0.59 | 31.24 | 24.67 | 0.194 |
| Ten-fold, linear regression | 1,303 | 7.52 ± 0.58 | 22.64 | 18.17 | 0.575 |
| Ten-fold, ridge regression | 1,303 | 7.53 ± 0.59 | 22.65 | 18.18 | 0.575 |
| Ten-fold, linear regression with group indicators | 1,303 | 4.40 ± 0.24 | 14.15 | 10.90 | 0.833 |
| Ten-fold, contemporary-group mean, candidate subset | 1,255 | 10.15 ± 0.52 | 30.91 | 24.51 | 0.196 |
| Ten-fold, linear regression, candidate subset | 1,255 | 7.37 ± 0.47 | 22.37 | 17.88 | 0.576 |
| Ten-fold, ridge regression, candidate subset | 1,255 | 7.38 ± 0.45 | 22.41 | 17.91 | 0.575 |
| Ten-fold, linear regression with group indicators, candidate subset | 1,255 | 4.40 ± 0.28 | 14.06 | 10.92 | 0.831 |
| Linear regression, location BE left out | 640 | 6.48 | 22.18 | 16.86 | 0.554 |
| Linear regression, location SL left out | 470 | 10.21 | 27.14 | 22.29 | 0.357 |
| Linear regression, location TK left out | 193 | 6.55 | 20.21 | 16.85 | 0.672 |

## Six-month screening thresholds applied to the public Brahman table (`tables/external_brahman_screening.csv`)

Reference and evaluation animals number 641 and 646 in 20 contemporary groups; four groups with fewer than five reference animals were excluded. The six-month weight is divided by the reference-animal mean of the same group and flagged below θ. Both θ values were selected in the primary cohort and are not retuned. The outcome is a twelve-month weight at or below the group-specific 20th percentile, defined within the evaluation animals or from the reference animals. The rows marked “yes” pair θ with the outcome definition under which it was selected in the primary cohort. Intervals are 95% percentile intervals from 10,000 positive/negative-stratified resamples. The all-positive F1 is 0.358 with evaluation-derived and 0.360 with reference-derived outcome thresholds. The same evaluation animals recur across rows.

| θ | Outcome thresholds from | Pairing used in primary cohort | Flagged | Positives | Precision | Recall | Specificity | F1 (95% interval) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.950 | Evaluation animals | yes | 231 | 141 | 0.519 | 0.851 | 0.780 | 0.645 (0.601–0.689) |
| 0.950 | Reference animals | no | 231 | 142 | 0.563 | 0.915 | 0.800 | 0.697 (0.658–0.737) |
| 0.865 | Evaluation animals | no | 117 | 141 | 0.821 | 0.681 | 0.958 | 0.744 (0.682–0.802) |
| 0.865 | Reference animals | yes | 117 | 142 | 0.855 | 0.704 | 0.966 | 0.772 (0.713–0.824) |

The external checks followed a post hoc plan written on 15 November 2026 before their results were computed. An English translation is included as `reproducibility/external_checks_plan.md`, and the checksum of the original plan is recorded with the results. the tables `tables/external_hanwoo_steers.csv`, `tables/external_brahman_forecast.csv`, `tables/external_brahman_screening.csv` report all planned analyses. The Brahman screening endpoint is contemporary-group-relative weight; sex is unrecorded, so differences between sexes may contribute to the low-weight subgroup. The external analyses assess weight outcomes.

## Additional comparator models on the primary partitions (`tables/comparators_cv.csv`)

Gradient-boosted trees (scikit-learn), XGBoost, LightGBM, TabPFN, a random forest and a linear mixed-effects growth model were fitted to the internal training animals of each partition in the supplied-gain condition. The tree ensembles were selected on the internal validation animals; the mixed-effects model has no tuning parameter. Ten-fold values are fold mean ± sample standard deviation; the later-cohort column gives test MAPE with a conditional 95% percentile interval from 2,000 resamples within recorded sex code. Linear regression is repeated from Table 2 and `tables/forecast_all_partitions.csv` for reference; rerunning it on these partitions reproduced those values. Selected gradient-boosting settings across the ten folds were a learning rate of 0.1 in 8 folds and 0.03 in 2, a maximum depth of 2 in 7 folds and 3 in 3, and 47–978 trees. The random forest selected a minimum leaf size of 1, 3 and 5 in 4, 5 and 1 folds. All eleven mixed-effects fits converged without warnings. XGBoost selected a learning rate of 0.1 in 3 folds, a maximum depth of 2 in 7 folds and 45–909 trees; LightGBM selected a learning rate of 0.1 in 6 folds, 4 leaves in 4 folds and 41–746 trees. TabPFN has no tuned setting and does not use the validation animals. XGBoost 3.4.1, LightGBM 4.7.0 and TabPFN 2.2.1 with PyTorch 2.8.0 were run in a separate Linux environment (NumPy 2.5.4, pandas 2.3.3, scikit-learn 1.6.1) under an addendum to the plan written before their results; linear regression in that environment reproduced the published errors, and TabPFN inference was local. The mixed-effects model uses weight, age and sex and predicts at the sex-specific median twelve-month age of the training animals. Its predictor specification therefore differs from the supplied-gain regression design matrix used by the other comparators. Fold-level values are in `tables/comparators_all_partitions.csv`. The plans are `reproducibility/comparators_plan.md` and `reproducibility/comparators_plan_addendum.md`.

| Model | Ten-fold MAPE (%) | RMSE (kg) | MAE (kg) | R² | Later-cohort MAPE (%) (95% interval) |
| --- | --- | --- | --- | --- | --- |
| Linear regression (reference) | 2.617 ± 0.280 | 12.113 ± 1.858 | 9.504 ± 0.990 | 0.951 ± 0.021 | 2.138 (1.646–2.641) |
| Gradient-boosted trees | 2.881 ± 0.285 | 13.533 ± 2.011 | 10.454 ± 1.080 | 0.939 ± 0.026 | 2.512 (1.894–3.151) |
| XGBoost | 2.855 ± 0.286 | 13.456 ± 2.111 | 10.391 ± 1.125 | 0.940 ± 0.027 | 2.663 (2.046–3.317) |
| LightGBM | 2.899 ± 0.375 | 13.407 ± 2.617 | 10.491 ± 1.542 | 0.939 ± 0.032 | 2.519 (1.905–3.159) |
| TabPFN | 2.578 ± 0.300 | 12.074 ± 2.005 | 9.353 ± 1.113 | 0.951 ± 0.023 | 1.954 (1.513–2.442) |
| Random forest | 3.118 ± 0.359 | 14.777 ± 2.642 | 11.370 ± 1.489 | 0.927 ± 0.035 | 2.633 (2.072–3.196) |
| Mixed-effects growth model | 4.699 ± 0.412 | 21.765 ± 2.165 | 16.917 ± 1.463 | 0.849 ± 0.022 | 3.212 (2.578–3.869) |
