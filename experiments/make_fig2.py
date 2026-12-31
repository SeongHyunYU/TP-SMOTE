"""results/make_fig2.py  Fig 2: TP-SMOTE performance across 30 repetitions (bench3_results.csv, method bs_final_noclip)"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
OUT = "figures/"; os.makedirs(OUT, exist_ok=True)
C = '#257de0'; TXT = '#191919'; PREV = 138 and 15/138
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#BBBBBB', 'text.color': TXT, 'axes.labelcolor': TXT})
d = pd.read_csv("results/bench3_results.csv"); d = d[d.method == 'bs_final_noclip'].sort_values('seed'); assert len(d) == 30
M = [('AUC', 'AUC'), ('PRAUC', 'PR-AUC'), ('F1', 'F1 score'), ('Sens', 'Sensitivity'), ('Spec', 'Specificity')]
fig, axes = plt.subplots(1, 5, figsize=(11, 3.4)); rng = np.random.RandomState(1)
for ax, (c, lab) in zip(axes, M):
    v = d[c].values
    ax.boxplot(v, widths=0.5, showfliers=False, patch_artist=True, boxprops=dict(facecolor='#cce3fd', edgecolor=C), medianprops=dict(color=C, lw=1.6),
               whiskerprops=dict(color=C), capprops=dict(color=C))
    ax.scatter(1 + rng.uniform(-0.14, 0.14, len(v)), v, s=14, color=C, alpha=0.75, edgecolors='white', linewidths=0.4, zorder=3)
    ax.axhline(v.mean(), color='#666666', lw=1, ls='--', zorder=1)
    ax.text(1.3, v.mean(), f"mean {v.mean():.3f}\nSD {v.std(ddof=1):.3f}", va='bottom', fontsize=7.5, color='#444444', bbox=dict(fc='white', ec='none', pad=0.5))
    if c == 'PRAUC':
        ax.axhline(PREV, color='#B03A2E', lw=1, ls=':'); ax.text(0.62, PREV + 0.006, f"prevalence {PREV:.3f}", fontsize=7.2, color='#B03A2E')
    ax.set_title(lab, fontsize=10, fontweight='bold'); ax.set_xticks([]); ax.set_xlim(0.55, 1.95)
    lo = min(v.min(), PREV if c == 'PRAUC' else 1) - 0.03; ax.set_ylim(max(0, lo), min(1.0, v.max() + 0.06)); ax.grid(axis='y', color='#E6E6E6', lw=0.7); ax.set_axisbelow(True)
fig.text(0.005, 0.5, "Value (pooled held-out predictions per repetition)", rotation=90, va='center', fontsize=8.5)
plt.tight_layout(rect=(0.015, 0, 1, 1)); plt.savefig(OUT + "Fig2.png", dpi=250); plt.savefig(OUT + "fig2.pdf"); plt.close()
print(d[[m for m, _ in M]].agg(['mean', 'std']).round(3))
