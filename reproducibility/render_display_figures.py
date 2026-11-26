"""Render Figures 2 and 3 of the article from the aggregate tables.

Presentation only: every plotted coordinate is read from the CSV files in tables/.
Figures carry panel letters and no embedded titles.

Usage (from the repository root):
    python reproducibility/render_display_figures.py --tables tables --out figures
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})

def save(fig, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix('.png'), dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def p3(tables, out):
    # Figure 2: ten-fold forecasting MAPE, mean and sample SD across the same outer folds.
    d = pd.read_csv(tables / 'table2_forecasting_cv.csv').set_index('model')
    rows = [('Sex_mean', 'Sex mean', '#999999'), ('Recent_gain', 'Recent growth extrapolation', '#999999'),
            ('OLS', 'Linear regression', '#2F6B9A'), ('Ridge', 'Ridge regression', '#2F6B9A'),
            ('LSTM_corrected', 'LSTM', '#BC8548'), ('Transformer_corrected', 'Transformer', '#BC8548')]
    keys = list(d.index)
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for i, (k, lab, col) in enumerate(rows):
        key = k if k in d.index else [x for x in keys if x.lower().startswith(k.split('_')[0].lower())][0]
        ax.barh(i, d.loc[key, 'MAPE_mean'], xerr=d.loc[key, 'MAPE_std'], color=col, capsize=3, error_kw=dict(lw=1.1))
    ax.set_yticks(range(len(rows)), [r[1] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel('MAPE (%) across the same ten outer test folds'); ax.grid(axis='x', alpha=.2); ax.set_axisbelow(True)
    fig.tight_layout(); save(fig, out / 'Figure2')

    # Figure 3: input-definition sensitivity; ten-fold mean and SD (a) and later-cohort test with 95% intervals (b).
    import json
    cv = pd.read_csv(tables / 'input_definition_cv.csv'); allp = pd.read_csv(tables / 'forecast_all_partitions.csv')
    tp = allp[allp.partition.astype(str) == 'temporal']
    conds = [('provided', 'Supplied gains'), ('no_gains', 'Gains removed'), ('recomputed', 'Recomputed gains'), ('recomputed_age', 'Recomputed gains + age')]
    models = [('OLS', 'Linear'), ('Ridge', 'Ridge'), ('LSTM', 'LSTM'), ('Transformer', 'Transformer')]
    colors = ['#264653', '#2a9d8f', '#e9c46a', '#d46b49']; x = np.arange(4); w = .18
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ci, (c, lab) in enumerate(conds):
        g = cv[cv.condition == c].set_index('model'); t = tp[tp.condition == c].set_index('model')
        v = [g.loc[m, 'MAPE_mean'] for m, _ in models]; sd = [g.loc[m, 'MAPE_sd'] for m, _ in models]
        axs[0].bar(x + (ci - 1.5) * w, v, w, color=colors[ci], label=lab, yerr=sd, capsize=1.5, error_kw={'linewidth': .7})
        v = [t.loc[m, 'MAPE'] for m, _ in models]; ci95 = [json.loads(t.loc[m, 'MAPE_ci95']) for m, _ in models]
        axs[1].bar(x + (ci - 1.5) * w, v, w, color=colors[ci], capsize=1.5, error_kw={'linewidth': .7},
                   yerr=[[v[i] - ci95[i][0] for i in range(4)], [ci95[i][1] - v[i] for i in range(4)]])
    for ax, s_, lab in zip(axs, 'ab', ['Animal-disjoint ten-fold evaluation', 'Later birth-cohort test (n = 43)']):
        ax.set_xticks(x, [m[1] for m in models]); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True); ax.set_ylim(bottom=0)
        ax.set_title('     ' + lab, loc='left', fontsize=9); ax.text(0, 1.025, s_, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom')
    axs[0].set_ylabel('Mean absolute percentage error (%)')
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(.5, 0))
    fig.tight_layout(rect=(0, .07, 1, 1)); save(fig, out / 'Figure3')


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--paper', choices=['p3'], default='p3')
    a.add_argument('--tables', default='tables'); a.add_argument('--out', default='figures'); a = a.parse_args()
    p3(Path(a.tables), Path(a.out))
    print('rendered', a.paper)
