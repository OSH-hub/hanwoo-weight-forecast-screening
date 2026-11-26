"""XGBoost, LightGBM and TabPFN on the partitions of the primary forecasting analysis.

Same internal training, validation and outer test animals as the primary comparison and comparators.py.
See comparators_plan_addendum.md. Requires the source records, forecast_v2.py in the same folder and,
for TabPFN, the publicly downloadable regression weights. TabPFN inference is local.

Usage:
  python comparators_extra.py --data PRIMARY_CSV --out NEW_DIR [--plan comparators_plan_addendum.md] [--device cuda]

Outputs are aggregate CSV/JSON; no animal identifier or per-animal prediction is written.
"""
from pathlib import Path
import argparse, hashlib, json, sys, time
from importlib.metadata import version
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecast_v2 import load, matrices, partition, metrics, bootstrap_mape   # noqa: E402

PARTS = [str(k) for k in range(1, 11)] + ['temporal']
OLS_CV, OLS_TEMPORAL = 2.6168420707774174, 2.1384869917443776   # published linear-regression MAPE


def mape(y, p): return float(np.mean(np.abs(p - y) / y) * 100)


def fit_xgb(Xtr, ytr, Xva, yva, seed):
    from xgboost import XGBRegressor
    best = None
    for lr in (0.03, 0.1):
        for depth in (2, 3):
            m = XGBRegressor(n_estimators=1000, learning_rate=lr, max_depth=depth, subsample=1.0, colsample_bytree=1.0, objective='reg:squarederror',
                             tree_method='hist', device='cpu', random_state=seed, n_jobs=4).fit(Xtr, ytr)
            scores = [mape(yva, m.predict(Xva, iteration_range=(0, k))) for k in range(1, 1001)]; k = int(np.argmin(scores))
            if best is None or scores[k] < best[0]: best = (scores[k], m, k + 1, lr, depth)
    _, m, n, lr, depth = best
    return (lambda X: m.predict(X, iteration_range=(0, n))), {'learning_rate': lr, 'max_depth': depth, 'trees': n}


def fit_lgbm(Xtr, ytr, Xva, yva, seed):
    from lightgbm import LGBMRegressor
    best = None
    for lr in (0.03, 0.1):
        for leaves in (4, 8):
            m = LGBMRegressor(n_estimators=1000, learning_rate=lr, num_leaves=leaves, min_child_samples=10, subsample=1.0, colsample_bytree=1.0,
                              random_state=seed, deterministic=True, force_row_wise=True, n_jobs=4, verbose=-1).fit(Xtr, ytr)
            scores = [mape(yva, m.predict(Xva, num_iteration=k)) for k in range(1, 1001)]; k = int(np.argmin(scores))
            if best is None or scores[k] < best[0]: best = (scores[k], m, k + 1, lr, leaves)
    _, m, n, lr, leaves = best
    return (lambda X: m.predict(X, num_iteration=n)), {'learning_rate': lr, 'num_leaves': leaves, 'trees': n}


def fit_tabpfn(Xtr, ytr, seed, device):
    from tabpfn import TabPFNRegressor
    m = TabPFNRegressor(device=device, random_state=seed).fit(Xtr, ytr)
    return m.predict


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--plan', default=None); ap.add_argument('--device', default='cuda')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    d, dt, ages, target_age, gains = load(a.data); _, X = matrices(d, ages, gains, 'provided'); X = np.asarray(X, float)
    y = d.MM12_WT.to_numpy(float); sex = d.SEX_NM.to_numpy()
    # environment check before any new model is fitted
    chk = {}
    for part in PARTS:
        (tr, va, te), seed = partition(d, part); chk[part] = mape(y[te], LinearRegression().fit(X[tr], y[tr]).predict(X[te]))
    cv_check = float(np.mean([chk[p] for p in PARTS[:-1]]))
    assert abs(cv_check - OLS_CV) < 1e-6 and abs(chk['temporal'] - OLS_TEMPORAL) < 1e-6, (cv_check, chk['temporal'])
    rows, info = [], {}
    for part in PARTS:
        (tr, va, te), seed = partition(d, part); preds = {}; t0 = time.time()
        f, hp_x = fit_xgb(X[tr], y[tr], X[va], y[va], seed); preds['XGBoost'] = f(X[te])
        f, hp_l = fit_lgbm(X[tr], y[tr], X[va], y[va], seed); preds['LightGBM'] = f(X[te])
        preds['TabPFN'] = fit_tabpfn(X[tr], y[tr], seed, a.device)(X[te])
        info[part] = {'seed': seed, 'n_train': len(tr), 'n_validation': len(va), 'n_test': len(te), 'XGBoost': hp_x, 'LightGBM': hp_l, 'seconds': round(time.time() - t0, 1)}
        for name, p in preds.items():
            p = np.asarray(p, float); r = {'partition': part, 'model': name, **metrics(y[te], p)}
            if part == 'temporal': r['MAPE_ci95'] = json.dumps(bootstrap_mape(y[te], p, sex[te]))
            rows.append(r)
        print(part, {k: round(mape(y[te], np.asarray(v, float)), 3) for k, v in preds.items()}, flush=True)
    df = pd.DataFrame(rows); df.to_csv(out / 'comparators_extra_all_partitions.csv', index=False)
    cv = df[df.partition != 'temporal'].groupby('model', sort=False)[['MAPE', 'RMSE', 'MAE', 'R2']].agg(['mean', 'std'])
    cv.columns = [f'{m}_{s}' for m, s in cv.columns]; cv.reset_index().to_csv(out / 'comparators_extra_cv.csv', index=False)
    dev = None
    if a.device == 'cuda':
        import torch; dev = torch.cuda.get_device_name(0)
    summary = {'date': '2026-11-15', 'plan_sha256': hashlib.sha256(Path(a.plan).read_bytes()).hexdigest() if a.plan else None,
               'input_sha256': hashlib.sha256(Path(a.data).read_bytes()).hexdigest(), 'ols_check': {'cv_mape': cv_check, 'temporal_mape': chk['temporal']},
               'versions': {m: version(m) for m in ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'lightgbm', 'tabpfn', 'torch']}, 'tabpfn_device': dev,
               'cv': json.loads(cv.reset_index().to_json(orient='records')),
               'temporal': json.loads(df[df.partition == 'temporal'].drop(columns='partition').to_json(orient='records')), 'partitions': info}
    (out / 'comparators_extra_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(cv.round(3).to_string()); print(df[df.partition == 'temporal'][['model', 'n', 'MAPE', 'RMSE', 'MAPE_ci95']].to_string())


if __name__ == '__main__':
    main()
