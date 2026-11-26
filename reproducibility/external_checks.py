"""External data checks for the Hanwoo twelve-month weight study.

Reduced-input regressions and the six-month screening thresholds are fitted or fixed on the primary cohort
and applied unchanged to public tables: Hanwoo steer trajectories (adatalab/hanwoo, weight_ku1 and weight_ku2)
and the Brahman table published as S1 of Crispim et al. (2015). Neural models are not used.

Usage:
  python external_checks.py --primary PRIMARY_CSV --ku1 weight_ku1.csv --ku2 weight_ku2.csv       --brahman journal.pone.0139906.s001.csv --brahman-candidate candidate_brahman_1255.csv --out NEW_DIR

Outputs are aggregate JSON and CSV files. No animal identifier is written.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

DPM = 30.4375   # days per month
SEED = 42
A = None        # parsed arguments
OUT = None


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float); e = p - y
    return {'n': int(len(y)), 'mape_pct': float(np.mean(np.abs(e) / y) * 100), 'rmse_kg': float(np.sqrt(np.mean(e ** 2))),
            'mae_kg': float(np.mean(np.abs(e))), 'bias_kg': float(np.mean(e)),
            'r2': float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))}


def boot(y, p, B=2000, seed=SEED):
    y, p = np.asarray(y, float), np.asarray(p, float); rng = np.random.default_rng(seed); n = len(y)
    rows = [metrics(y[i], p[i]) for i in (rng.integers(0, n, n) for _ in range(B))]
    return {k: [float(np.percentile([r[k] for r in rows], 2.5)), float(np.percentile([r[k] for r in rows], 97.5))]
            for k in ('mape_pct', 'rmse_kg', 'mae_kg', 'bias_kg')}


def load_primary():
    d = pd.read_csv(A.primary).drop_duplicates('BRCD_INFO', keep='first').reset_index(drop=True)
    for c in ('BRTH_YMD', 'MM6_MSMT_YMD', 'MM9_MSMT_YMD', 'MM12_MSMT_YMD'): d[c] = pd.to_datetime(d[c].astype(str), format='%Y%m%d')
    d['age6'] = (d.MM6_MSMT_YMD - d.BRTH_YMD).dt.days; d['age9'] = (d.MM9_MSMT_YMD - d.BRTH_YMD).dt.days
    d['age12'] = (d.MM12_MSMT_YMD - d.BRTH_YMD).dt.days
    d['gain69'] = (d.MM9_WT - d.MM6_WT) / (d.age9 - d.age6); d['horizon'] = d.age12 - d.age9
    return d


H2 = ['MM9_WT', 'gain69', 'horizon', 'age9']


def ku_evaluable(df, group_cols, exclude_codes=()):
    rows = []
    for key, g in df.dropna(subset=['weight']).groupby(group_cols):
        code = key[-1] if isinstance(key, tuple) else key
        if code in exclude_codes: continue
        g = g.sort_values('month'); early = g[g.month <= 10.0]
        if len(early) < 2 or early.month.iloc[-1] < 8.0: continue
        a, b = early.iloc[-2], early.iloc[-1]
        win = g[(g.month >= 11.0) & (g.month <= 13.0) & (g.month > b.month)]
        if win.empty: continue
        t = win.iloc[(win.month - 12.0).abs().argsort().iloc[0]]
        rows.append({'w_a': a.weight, 'm_a': a.month, 'w_b': b.weight, 'm_b': b.month, 'm_t': t.month, 'y': t.weight})
    e = pd.DataFrame(rows)
    e['MM9_WT'] = e.w_b; e['gain69'] = (e.w_b - e.w_a) / ((e.m_b - e.m_a) * DPM)
    e['horizon'] = (e.m_t - e.m_b) * DPM; e['age9'] = e.m_b * DPM
    e['extrap'] = e.w_b + (e.w_b - e.w_a) / (e.m_b - e.m_a) * (e.m_t - e.m_b)
    return e


def part_a(d, res):
    full = LinearRegression().fit(d[H2], d.MM12_WT); m_only = d[d.SEX_NM == 'M']
    hm = LinearRegression().fit(m_only[H2], m_only.MM12_WT)
    res['A_model_H2'] = {'features': H2, 'coef': dict(zip(H2, map(float, full.coef_))), 'intercept': float(full.intercept_), 'n_train': len(d),
                         'train_range': {c: [float(d[c].min()), float(d[c].max())] for c in H2}}
    res['A_model_H2_M'] = {'coef': dict(zip(H2, map(float, hm.coef_))), 'intercept': float(hm.intercept_), 'n_train': len(m_only)}
    folds = []
    for tr, te in KFold(10, shuffle=True, random_state=SEED).split(d):
        m = LinearRegression().fit(d.iloc[tr][H2], d.iloc[tr].MM12_WT); folds.append(metrics(d.iloc[te].MM12_WT, m.predict(d.iloc[te][H2])))
    res['A_internal_cv_H2'] = {k: [float(np.mean([f[k] for f in folds])), float(np.std([f[k] for f in folds], ddof=1))] for k in ('mape_pct', 'rmse_kg', 'mae_kg', 'r2')}
    k1 = pd.read_csv(A.ku1, dtype={'animal': str}); k2 = pd.read_csv(A.ku2, dtype={'animal': str})
    dup = k2.groupby('animal').treat.nunique(); dup = set(dup[dup > 1].index)
    sets = {'KU1': ku_evaluable(k1, ['animal']), 'KU2': ku_evaluable(k2, ['treat', 'animal'], dup)}
    sets['KU1+KU2'] = pd.concat([sets['KU1'], sets['KU2']], ignore_index=True)
    table = []
    for name, e in sets.items():
        rng_tr = res['A_model_H2']['train_range']
        outside = {c: int(((e[c] < rng_tr[c][0]) | (e[c] > rng_tr[c][1])).sum()) for c in H2}
        any_out = int(np.any([(e[c] < rng_tr[c][0]) | (e[c] > rng_tr[c][1]) for c in H2], axis=0).sum())
        desc = {c: [float(e[c].min()), float(e[c].median()), float(e[c].max())] for c in H2 + ['m_a', 'm_b', 'm_t', 'y']}
        block = {'n': len(e), 'input_summary_min_median_max': desc, 'outside_training_range': outside, 'animals_any_input_outside': any_out}
        for label, pred in (('H2_frozen', full.predict(e[H2])), ('H2_M_frozen', hm.predict(e[H2])), ('deterministic_extrapolation', e.extrap.values)):
            m = metrics(e.y, pred); ci = boot(e.y, pred); block[label] = {'point': m, 'ci95': ci}
            table.append({'dataset': name, 'model': label, **m, **{f'{k}_lo': v[0] for k, v in ci.items()}, **{f'{k}_hi': v[1] for k, v in ci.items()}})
        res[f'A_{name}'] = block
    pd.DataFrame(table).to_csv(OUT / 'A_hanwoo_steer_external.csv', index=False)


def ridge_fit_predict(Xtr, ytr, Xte, seed):
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=seed)
    sc = StandardScaler().fit(Xa); best = None
    for alpha in [10.0 ** k for k in range(-4, 5)]:
        m = Ridge(alpha=alpha).fit(sc.transform(Xa), ya); s = np.mean(np.abs(m.predict(sc.transform(Xv)) - yv) / yv)
        if best is None or s < best[0]: best = (s, m)
    return best[1].predict(sc.transform(Xte))


def brahman_cv(b):
    b = b.reset_index(drop=True); X = b[['WT0', 'WT6']].values; y = b.WT12.values
    dm = pd.get_dummies(b.Cohort, dtype=float).values; Xc = np.hstack([X, dm]); per = {k: [] for k in ('cohort_mean', 'ols', 'ols_cohort', 'ridge')}
    for f, (tr, te) in enumerate(KFold(10, shuffle=True, random_state=SEED).split(b)):
        cm = b.iloc[tr].groupby('Cohort').WT12.mean(); pm = b.iloc[te].Cohort.map(cm).fillna(y[tr].mean()).values
        per['cohort_mean'].append(metrics(y[te], pm))
        per['ols'].append(metrics(y[te], LinearRegression().fit(X[tr], y[tr]).predict(X[te])))
        per['ols_cohort'].append(metrics(y[te], LinearRegression().fit(Xc[tr], y[tr]).predict(Xc[te])))
        per['ridge'].append(metrics(y[te], ridge_fit_predict(X[tr], y[tr], X[te], SEED + 7 * f)))
    return {m: {k: [float(np.mean([f[k] for f in v])), float(np.std([f[k] for f in v], ddof=1))] for k in ('mape_pct', 'rmse_kg', 'mae_kg', 'r2')} for m, v in per.items()}


def screen_metrics(flag, pos):
    tp = int((flag & pos).sum()); fp = int((flag & ~pos).sum()); fn = int((~flag & pos).sum()); tn = int((~flag & ~pos).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'flagged': tp + fp, 'positives': tp + fn, 'precision': pr, 'recall': rc,
            'f1': 2 * pr * rc / (pr + rc) if pr + rc else 0.0, 'specificity': tn / (tn + fp) if tn + fp else 0.0}


def screen_boot(flag, pos, B=10000, seed=SEED):
    rng = np.random.default_rng(seed); ip, ineg = np.where(pos)[0], np.where(~pos)[0]; acc = {k: [] for k in ('precision', 'recall', 'f1', 'specificity')}
    for _ in range(B):
        i = np.concatenate([rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))]); m = screen_metrics(flag[i], pos[i])
        for k in acc: acc[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in acc.items()}


def part_b(d, res):
    raw = pd.read_csv(A.brahman, sep=';')
    for c in ('WT0', 'WT6', 'WT12'): raw[c] = pd.to_numeric(raw[c], errors='coerce')
    br = raw[raw.Sgrp == 'BRAH']; b = br.dropna(subset=['WT0', 'WT6', 'WT12']).reset_index(drop=True)
    res['B_sample'] = {'brah_rows': len(br), 'with_wt0_wt6_wt12': len(b), 'cohorts': int(b.Cohort.nunique()), 'bloc_counts': b.Bloc.value_counts().to_dict(),
                       'wt_mean_sd': {c: [float(b[c].mean()), float(b[c].std())] for c in ('WT0', 'WT6', 'WT12')},
                       'primary_mean_sd': {'birth': [float(d.DELV_WT.mean()), float(d.DELV_WT.std())], 'm6': [float(d.MM6_WT.mean()), float(d.MM6_WT.std())], 'm12': [float(d.MM12_WT.mean()), float(d.MM12_WT.std())]}}
    # B1: frozen transfer of the primary-cohort regression
    m = LinearRegression().fit(d[['DELV_WT', 'MM6_WT']].values, d.MM12_WT); p = m.predict(b[['WT0', 'WT6']].values)
    cal = LinearRegression().fit(p.reshape(-1, 1), b.WT12)
    folds = []
    for tr, te in KFold(10, shuffle=True, random_state=SEED).split(d):
        mm = LinearRegression().fit(d.iloc[tr][['DELV_WT', 'MM6_WT']].values, d.iloc[tr].MM12_WT); folds.append(metrics(d.iloc[te].MM12_WT, mm.predict(d.iloc[te][['DELV_WT', 'MM6_WT']].values)))
    res['B1_frozen_transfer'] = {'model': {'coef_birth': float(m.coef_[0]), 'coef_m6': float(m.coef_[1]), 'intercept': float(m.intercept_), 'n_train': len(d)},
                                 'internal_cv_mape_mean_sd': [float(np.mean([f['mape_pct'] for f in folds])), float(np.std([f['mape_pct'] for f in folds], ddof=1))],
                                 'point': metrics(b.WT12, p), 'ci95': boot(b.WT12, p),
                                 'calibration_slope': float(cal.coef_[0]), 'calibration_intercept': float(cal.intercept_),
                                 'wt6_outside_training_range': int(((b.WT6 < d.MM6_WT.min()) | (b.WT6 > d.MM6_WT.max())).sum())}
    # B2: baselines refitted within the Brahman table
    res['B2_within_brahman_cv'] = brahman_cv(b)
    cand = pd.read_csv(A.brahman_candidate); res['B2_within_candidate1255_cv'] = {'n': len(cand), **brahman_cv(cand)}
    lobo = {}
    for bl in sorted(b.Bloc.unique()):
        tr, te = b[b.Bloc != bl], b[b.Bloc == bl]
        lobo[bl] = {'n_train': len(tr), **metrics(te.WT12, LinearRegression().fit(tr[['WT0', 'WT6']].values, tr.WT12).predict(te[['WT0', 'WT6']].values))}
    res['B2_leave_one_bloc_out_ols'] = lobo
    rows = [{'analysis': 'B1 frozen Hanwoo OLS(birth, 6-month)', **res['B1_frozen_transfer']['point']}]
    for k, v in res['B2_within_brahman_cv'].items(): rows.append({'analysis': f'B2 10-fold {k}', 'n': len(b), **{a: x[0] for a, x in v.items()}, **{a + '_sd': x[1] for a, x in v.items()}})
    for k, v in lobo.items(): rows.append({'analysis': f'B2 leave-out Bloc {k} OLS', **v})
    pd.DataFrame(rows).to_csv(OUT / 'B_brahman_forecast.csv', index=False)
    # B3: screening with frozen thresholds
    ref_idx, ev_idx = train_test_split(np.arange(len(b)), test_size=0.5, random_state=SEED, stratify=b.Cohort.where(b.Cohort.map(b.Cohort.value_counts()) >= 2, 'small'))
    ref, ev = b.iloc[ref_idx], b.iloc[ev_idx]
    ok = ref.Cohort.value_counts(); ok = set(ok[ok >= 5].index); dropped = sorted(set(b.Cohort) - ok)
    ref, ev = ref[ref.Cohort.isin(ok)], ev[ev.Cohort.isin(ok)].copy()
    ratio = (ev.WT6 / ev.Cohort.map(ref.groupby('Cohort').WT6.mean())).values
    pos_i = (ev.WT12 <= ev.Cohort.map(ev.groupby('Cohort').WT12.quantile(0.2))).values
    pos_ii = (ev.WT12 <= ev.Cohort.map(ref.groupby('Cohort').WT12.quantile(0.2))).values
    out = {'n_reference': len(ref), 'n_evaluation': len(ev), 'cohorts_used': len(ok), 'cohorts_dropped': dropped, 'cells': {}}; srows = []
    for theta in (0.950, 0.865):
        flag = ratio < theta
        for lab, pos in (('i_evaluation_relative', pos_i), ('ii_reference_anchored', pos_ii)):
            mt = screen_metrics(flag, pos); ci = screen_boot(flag, pos); prev = pos.mean()
            cell = {'point': mt, 'ci95': ci, 'all_positive_f1': float(2 * prev / (1 + prev)), 'matches_manuscript_pairing': (theta == 0.950) == (lab[0:2] == 'i_')}
            out['cells'][f'theta_{theta:.3f}__{lab}'] = cell
            srows.append({'theta': theta, 'outcome': lab, **mt, **{f'{k}_lo': v[0] for k, v in ci.items()}, **{f'{k}_hi': v[1] for k, v in ci.items()}, 'all_positive_f1': cell['all_positive_f1'], 'manuscript_pairing': cell['matches_manuscript_pairing']})
    res['B3_screening_transfer'] = out; pd.DataFrame(srows).to_csv(OUT / 'B_brahman_screening.csv', index=False)


def main():
    global A, OUT
    ap = argparse.ArgumentParser()
    for k in ('primary', 'ku1', 'ku2', 'brahman', 'brahman-candidate', 'out'): ap.add_argument('--' + k, required=True)
    ap.add_argument('--plan-sha256', default=None, help='SHA-256 of the analysis plan written before the results')
    A = ap.parse_args(); OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=False)
    res = {'date': '2026-11-15', 'plan_sha256': A.plan_sha256,
           'inputs_sha256': {'primary': sha(A.primary), 'ku1': sha(A.ku1), 'ku2': sha(A.ku2), 'brahman_s1': sha(A.brahman), 'brahman_candidate': sha(A.brahman_candidate)},
           'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': __import__('sklearn').__version__}}
    d = load_primary(); assert len(d) == 611, len(d)
    part_a(d, res); part_b(d, res)
    (OUT / 'external_checks_results.json').write_text(json.dumps(res, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
