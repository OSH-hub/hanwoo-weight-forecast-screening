# Addendum to the comparator plan: XGBoost, LightGBM and TabPFN (15 November 2026)

Written after the first three comparators (gradient-boosted trees in scikit-learn, random forest, mixed-effects growth model) had been computed and reported, and before any result of the three models below was computed. The SHA-256 of this file is recorded in the results. Every model listed here is reported regardless of its result. Earlier results are not changed.

## Partitions and inputs

Identical to `comparators_plan.md`: the same ten outer folds, the same internal training and validation animals, the same later-cohort partition, and the supplied-gain regression design matrix. Fitting uses internal training animals only; validation animals are used only for selection; no refit on training plus validation. A check that ordinary least squares reproduces the published fold errors on the computing environment is run first, and the run stops if it does not.

## Models

1. XGBoost (`XGBRegressor`, squared error, subsample 1.0, colsample 1.0, random_state = partition seed, histogram tree method on CPU). Grid: learning rate {0.03, 0.1} × maximum depth {2, 3}, up to 1,000 trees. The configuration and number of trees are chosen by validation MAPE (first minimum in grid order, then smallest tree count). This is the grid used for the scikit-learn gradient-boosted trees.
2. LightGBM (`LGBMRegressor`, squared error, no row or column subsampling, min_child_samples 10, random_state = partition seed, deterministic). Grid: learning rate {0.03, 0.1} × number of leaves {4, 8}, up to 1,000 trees, chosen in the same way.
3. TabPFN (`TabPFNRegressor`, the publicly downloadable regression weights, default settings, random_state = partition seed, run on a GPU). It is fitted in-context on the internal training animals. It has no tuned setting and does not use the validation animals. The prediction is the default point output of the package. Inference is local; no record is sent to an external service.

## Reporting

As in `comparators_plan.md`: ten-fold mean ± sample standard deviation of MAPE, RMSE, MAE and R², every fold value, the later-cohort MAPE with a conditional 95% interval from 2,000 resamples within recorded sex code, selected settings, and package versions. If the TabPFN weights cannot be obtained without accepting additional terms, TabPFN is reported as not run.
