"""Additional comparator models on the partitions of the primary forecasting analysis.

Gradient-boosted trees, a random forest and a linear mixed-effects growth model are fitted on the same
internal training animals, selected on the same validation animals and evaluated on the same outer test
animals as the primary comparison. See comparators_plan.md. Requires the source records.

Usage:
  python comparators.py --data PRIMARY_CSV --out NEW_DIR [--plan comparators_plan.md]

forecast_v2.py must be importable (same folder). Outputs are aggregate CSV/JSON; no animal identifier
or per-animal prediction is written.
"""
from pathlib import Path
import argparse, hashlib, json, sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecast_v2 import load, matrices, partition, metrics, bootstrap_mape, WEIGHTS   # noqa: E402

PARTS = [str(k) for k in range(1, 11)] + ['temporal']
SEXES = ['F', 'M', 'N']


def mape(y, p): return float(np.mean(np.abs(p - y) / y) * 100)


def fit_gbrt(Xtr, ytr, Xva, yva, seed):
    best = None
    for lr in (0.03, 0.1):
        for depth in (2, 3):
            m = GradientBoostingRegressor(learning_rate=lr, max_depth=depth, n_estimators=1000, subsample=1.0, random_state=seed).fit(Xtr, ytr)
            scores = [mape(yva, p) for p in m.staged_predict(Xva)]; k = int(np.argmin(scores))
            if best is None or scores[k] < best[0]: best = (scores[k], m, k + 1, lr, depth)
    _, m, n, lr, depth = best
    return (lambda X: list(m.staged_predict(X))[n - 1]), {'learning_rate': lr, 'max_depth': depth, 'trees': n}


def fit_rf(Xtr, ytr, Xva, yva, seed):
    best = None
    for leaf in (1, 3, 5):
        m = RandomForestRegressor(n_estimators=500, min_samples_leaf=leaf, random_state=seed, n_jobs=4).fit(Xtr, ytr); s = mape(yva, m.predict(Xva))
        if best is None or s < best[0]: best = (s, m, leaf)
    return best[1].predict, {'min_samples_leaf': best[2]}


def fixed_design(age, sex):
    """sex code x (1, t, t^2, t^3); columns ordered by sex then power."""
    cols = []
    for s in SEXES:
        ind = (sex == s).astype(float)
        for k in range(4): cols.append(ind * age ** k)
    return np.column_stack(cols)


def fit_mixed(d, ages, target_age, tr, te):
    """Returns predictions for te at the sex-specific median twelve-month age of tr, and fit information."""
    sex = d.SEX_NM.to_numpy(); W = d[WEIGHTS].to_numpy(float); y12 = d.MM12_WT.to_numpy(float)
    A = np.column_stack([ages, target_age]) / 365.0; Y = np.column_stack([W, y12])             # five records per animal
    rows_age = A[tr].ravel(); rows_y = Y[tr].ravel(); rows_sex = np.repeat(sex[tr], 5); groups = np.repeat(np.arange(len(tr)), 5)
    exog = fixed_design(rows_age, rows_sex); exog_re = np.column_stack([np.ones_like(rows_age), rows_age])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        res = sm.MixedLM(rows_y, exog, groups=groups, exog_re=exog_re).fit(reml=True, method='lbfgs', maxiter=500)
    beta = np.asarray(res.fe_params); D = np.asarray(res.cov_re); s2 = float(res.scale)
    med = {s: float(np.median(target_age[tr][sex[tr] == s])) / 365.0 for s in SEXES if (sex[tr] == s).any()}
    overall = float(np.median(target_age[tr])) / 365.0
    pred = np.empty(len(te))
    for j, i in enumerate(te):
        a = ages[i] / 365.0; s = np.array([sex[i]] * 4); X = fixed_design(a, s); Z = np.column_stack([np.ones(4), a])
        V = Z @ D @ Z.T + s2 * np.eye(4); b = D @ Z.T @ np.linalg.solve(V, W[i] - X @ beta)
        t = med.get(sex[i], overall)
        pred[j] = float(fixed_design(np.array([t]), np.array([sex[i]]))[0] @ beta + np.array([1.0, t]) @ b)
    info = {'converged': bool(res.converged), 'warnings': sorted({type(x.message).__name__ for x in w}), 'residual_sd': float(np.sqrt(s2)),
            'random_intercept_sd': float(np.sqrt(D[0, 0])), 'random_slope_sd': float(np.sqrt(D[1, 1]))}
    return pred, info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True); ap.add_argument('--plan', default=None)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    d, dt, ages, target_age, gains = load(a.data); _, X = matrices(d, ages, gains, 'provided'); y = d.MM12_WT.to_numpy(float); sex = d.SEX_NM.to_numpy()
    rows, info = [], {}
    for part in PARTS:
        (tr, va, te), seed = partition(d, part)
        preds = {'OLS_check': LinearRegression().fit(X[tr], y[tr]).predict(X[te])}
        f, hp_g = fit_gbrt(X[tr], y[tr], X[va], y[va], seed); preds['GBRT'] = f(X[te])
        f, hp_r = fit_rf(X[tr], y[tr], X[va], y[va], seed); preds['Random_forest'] = f(X[te])
        preds['Mixed_growth'], mi = fit_mixed(d, ages, target_age, tr, te)
        info[part] = {'seed': seed, 'n_train': len(tr), 'n_validation': len(va), 'n_test': len(te), 'GBRT': hp_g, 'Random_forest': hp_r, 'Mixed_growth': mi}
        for name, p in preds.items():
            r = {'partition': part, 'model': name, **metrics(y[te], p)}
            if part == 'temporal': r['MAPE_ci95'] = json.dumps(bootstrap_mape(y[te], np.asarray(p), sex[te]))
            rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(out / 'comparators_all_partitions.csv', index=False)
    cv = df[df.partition != 'temporal'].groupby('model', sort=False)[['MAPE', 'RMSE', 'MAE', 'R2']].agg(['mean', 'std'])
    cv.columns = [f'{m}_{s}' for m, s in cv.columns]; cv.reset_index().to_csv(out / 'comparators_cv.csv', index=False)
    summary = {'date': '2026-11-15', 'plan_sha256': hashlib.sha256(Path(a.plan).read_bytes()).hexdigest() if a.plan else None,
               'input_sha256': hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),
               'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': __import__('sklearn').__version__, 'statsmodels': sm.__version__},
               'cv': json.loads(cv.reset_index().to_json(orient='records')),
               'temporal': json.loads(df[df.partition == 'temporal'].drop(columns='partition').to_json(orient='records')), 'partitions': info}
    (out / 'comparators_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(cv.round(3).to_string()); print(df[df.partition == 'temporal'][['model', 'n', 'MAPE', 'RMSE', 'MAPE_ci95']].to_string())
    print({p: (v['GBRT'], v['Random_forest'], v['Mixed_growth']['converged'], v['Mixed_growth']['warnings']) for p, v in info.items()})


if __name__ == '__main__':
    main()
