# Analysis plan for additional comparator models (15 November 2026)

Written before any comparator result was computed. The SHA-256 of this file is recorded in the results. It is a same-day plan for an additional retrospective analysis, not a prospective preregistration. Every model listed here is reported regardless of its result. The primary comparison (Table 2) is not changed and no existing model is retuned.

## Purpose

The primary comparison contains linear and ridge regression, two growth-based baselines, an LSTM and a Transformer. Tree ensembles and mixed-effects growth models are common alternatives for small tabular and longitudinal data. They are added as comparators on exactly the same partitions.

## Partitions and inputs

- The same ten outer folds (`KFold(10, shuffle=True, random_state=42)`), the same internal training/validation split within each fold (20%, sex-stratified, seed 42 + 7(f − 1)) and the same later-cohort partition (training births to 2019, validation 2020, test 2021).
- Supplied-gain input condition only: four weights, three supplied daily gains, birth month and two sex indicators (the regression design matrix of the primary analysis).
- Models are fitted on internal training animals. Validation animals are used only for selection. No refit on training plus validation. Outer test animals are used only for evaluation.
- A check that ordinary least squares on these partitions reproduces the published fold errors is run first.

## Models

1. Gradient-boosted regression trees (scikit-learn `GradientBoostingRegressor`, squared error, subsample 1.0, random_state = partition seed). Grid: learning rate {0.03, 0.1} × maximum depth {2, 3}, up to 1,000 trees. The configuration and the number of trees are chosen by validation MAPE (first minimum in grid order, then smallest tree count).
2. Random forest (scikit-learn `RandomForestRegressor`, 500 trees, random_state = partition seed). Minimum samples per leaf {1, 3, 5} chosen by validation MAPE (first minimum).
3. Linear mixed-effects growth model (statsmodels `MixedLM`, REML). Long-format records of internal training animals at birth, weaning, six, nine and twelve months with actual ages in years. Fixed effects: sex code × (1, age, age², age³). Random effects: animal-specific intercept and age slope with unstructured covariance. For a held-out animal the random effects are predicted (empirical Bayes) from its four early records only, and the twelve-month weight is predicted at the sex-specific median twelve-month age of the internal training animals. The held-out animal's target date and weight are not used. This model has no tuning parameter and does not use the validation animals, supplied gains or birth month.

## Reporting

- Ten-fold mean ± sample standard deviation of MAPE, RMSE, MAE and R², and every fold value.
- Later-cohort test: MAPE with a conditional 95% percentile interval from 2,000 resamples within recorded sex code (seed 42), as in the primary analysis.
- Selected hyperparameters per partition.
- If a mixed-model fit fails to converge in a partition, the failure is reported and that partition is not silently replaced.
- Differences are descriptive. No significance test across the ten folds is used.
