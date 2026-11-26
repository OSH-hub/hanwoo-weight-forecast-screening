# Analysis plan for the external data checks (15 November 2026)

This is an English translation of the plan that was written before the results were computed. The SHA-256 of the original plan file is recorded as `plan_sha256` in `results/external/external_checks_results.json`. It is a same-day plan for an additional retrospective analysis, not a prospective preregistration. Every analysis listed here is reported regardless of its result.

## Premises

- No external table allows the primary models (birth, weaning, six-month and nine-month weights, sex code, birth month and daily gains) to be applied as they are. The Hanwoo steer tables lack birth and weaning weights; the Brahman table lacks weaning and nine-month weights and sex.
- Reduced-input regressions are therefore fitted to the primary cohort (611 animals), their coefficients are fixed, and they are applied to the external tables without refitting or recalibration. Neural models are not part of this analysis.
- External values are not edited or imputed. External results are not used to reselect models or thresholds.

## A. Public Hanwoo steer tables (adatalab/hanwoo, weight_ku1 and weight_ku2)

1. Evaluable animals: the rule of the Methods section "Additional public growth data". The last two observations at or before ten months (the later one at least eight months) are the inputs; the observation nearest twelve months within eleven to thirteen months is the target. A code appearing in two treatment groups of weight_ku2 is excluded with both trajectories. Missing weights are excluded.
2. Frozen model: ordinary least squares on all 611 primary animals. Outcome: twelve-month weight. Predictors: nine-month weight, daily gain between the six- and nine-month weighings (kg/day, from observed weights and dates), forecast interval (days from the nine-month to the twelve-month weighing) and age in days at the nine-month weighing. Sex is not used.
3. Sensitivity: the same model fitted to M-coded animals only.
4. External inputs: later input weight, daily gain between the two inputs, target age minus later input age, later input age. Months are converted to days by 30.4375.
5. Metrics: MAPE, RMSE, MAE and mean error (prediction minus observation), with 95% percentile intervals from 2,000 resamples of animals (seed 42). Straight-line extrapolation on the same animals is reported alongside.
6. The number of animals with any input outside the primary-cohort range is reported.
7. Reference: ten-fold cross-validation of the frozen-model specification in the primary cohort (KFold, shuffle, random_state 42).

## B. Public Brahman table (Crispim et al. 2015, PLOS ONE, S1)

Breed, country and production system differ. There is no sex column and ages are nominal.

1. Sample: animals with Sgrp = BRAH and observed WT0, WT6 and WT12. The 1,255-animal candidate subset with all six weights is a sensitivity sample for B2.
2. B1, frozen transfer: ordinary least squares (twelve-month weight on birth and six-month weight) fitted to the 611 primary animals and applied unchanged. MAPE, RMSE, MAE, mean error, calibration slope and intercept (observed on predicted), intervals from 2,000 resamples.
3. B2, baselines within the table (ten-fold, KFold shuffle random_state 42): contemporary-group (Cohort) mean; OLS (birth, six-month); OLS with Cohort indicators; ridge (birth, six-month; penalty from 10^-4 to 10^4 by MAPE on 20% of each training fold). OLS (birth, six-month) is also evaluated leaving out each location (Bloc) in turn.
4. B3, transfer of the screening rule: six-month relative deviation with thresholds fixed from the primary cohort (theta = 0.950 for the evaluation-relative outcome; theta = 0.865 for the training-anchored outcome).
   - Animals are split in half within Cohort into reference and evaluation animals (seed 42). Cohorts with fewer than five reference animals are excluded and counted.
   - Reference value: mean WT6 of reference animals in the Cohort. The primary analysis used sex-code groups; this table has no sex field.
   - Outcome: WT12 at or below the Cohort-specific 20th percentile, defined (i) within the evaluation animals or (ii) from the reference animals.
   - All four combinations of theta and outcome definition are reported. The combinations matching the article are (0.950, i) and (0.865, ii).
   - Metrics: precision, recall, F1, specificity, 95% intervals from 10,000 positive/negative-stratified resamples, and the all-positive F1.

## Interpretation rules

- A is an external check of a reduced-input regression in an independent source of the same breed. It is not external validation of the four primary models.
- B1 examines transfer to a population with another breed and production system and is reported even if it fails.
- B2 asks whether simple regression baselines behave similarly in another table; it contains no neural comparison.
- The external tables contain no health outcomes. Screening results concern relative low weight only.
