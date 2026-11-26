"""Draw the study-design flowchart (Figure 1) from the counts stated in the Methods.

Presentation only: no data file is read. Usage:
    python render_study_design_figure.py --out figures
"""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
EDGE = '#333333'
FILL = {'data': '#E8EEF4', 'split': '#F4F1E8', 'forecast': '#E3F1EC', 'screen': '#F8E9E1', 'external': '#EEEAF4'}


def box(ax, x, y, w, h, title, lines, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.012',
                                linewidth=0.9, edgecolor=EDGE, facecolor=FILL[kind]))
    ax.text(x + w / 2, y + h - 0.022, title, ha='center', va='top', fontsize=7.0, fontweight='bold')
    ax.text(x + w / 2, y + h - 0.056, '\n'.join(lines), ha='center', va='top', fontsize=6.4, linespacing=1.4)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='-|>', lw=0.9, color=EDGE, shrinkA=0, shrinkB=0))


def draw(out):
    fig, ax = plt.subplots(figsize=(7.1, 5.5))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

    # Row 1: records
    box(ax, 0.02, 0.80, 0.96, 0.18, 'Public Hanwoo growth records (611 animals after removing one duplicate)',
        ['Inputs: recorded weights at birth, weaning, six months and nine months,',
         'supplied daily gains, sex code and birth month',
         'Target: recorded nominal twelve-month weight'], 'data')

    # Row 2: partitions
    box(ax, 0.02, 0.555, 0.27, 0.175, 'Ten-fold cross-validation',
        ['all 611 animals, animal-disjoint;', '20% of each training set', 'held out for model selection'], 'split')
    box(ax, 0.31, 0.555, 0.27, 0.175, 'Later-cohort test',
        ['training: births to 2019 (445)', 'validation: births in 2020 (123)', 'test: births in 2021 (43)'], 'split')
    box(ax, 0.61, 0.555, 0.37, 0.175, 'Fixed split',
        ['training 427, validation 92, test 92', '(sex-stratified, animal-disjoint);', 'used for the screening analyses'], 'split')

    # Row 3: analyses
    box(ax, 0.02, 0.235, 0.56, 0.245, 'Forecasting of twelve-month weight',
        ['Baselines: sex mean, recent-growth extrapolation',
         'Primary models: linear regression, ridge regression,',
         'LSTM, Transformer',
         'Post hoc comparators: tree ensembles,',
         'mixed-effects growth model, TabPFN',
         'Metrics: MAPE, RMSE, MAE, R²; four predictor definitions'], 'forecast')
    box(ax, 0.61, 0.235, 0.37, 0.245, 'Screening for low relative weight',
        ['Observed six- or nine-month weight', 'against training sex-code reference',
         'Outcome: lowest 20% at twelve months', 'Metrics: precision, recall, F1,',
         'bootstrap intervals'], 'screen')

    # Row 4: external
    box(ax, 0.02, 0.0, 0.96, 0.165, 'External data checks (coefficients and thresholds frozen from the primary cohort)',
        ['Reduced-input regressions: public Hanwoo steer tables (31 and 15 animals), Brahman table (1,303 animals)',
         'Six-month screening threshold: Brahman evaluation animals (646) with local reference means'], 'external')

    for xc in (0.155, 0.445, 0.795):
        arrow(ax, xc, 0.80, xc, 0.732)
        arrow(ax, xc, 0.555, xc, 0.482)
    arrow(ax, 0.30, 0.235, 0.30, 0.167)
    arrow(ax, 0.795, 0.235, 0.795, 0.167)

    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'Figure1.png', dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(out / 'Figure1.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', default='figures'); a = p.parse_args()
    draw(Path(a.out))
