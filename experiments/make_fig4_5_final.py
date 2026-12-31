"""results/make_fig4_5_final.py  Combined Fig 4 (a top-15 mean|SHAP|, b beeswarm, c dependence x4) and Fig 5 (a tau histogram, b top-5 frequency)
from results/shap_final_values.npz (TP-SMOTE, 20 repetitions x 5 folds, held-out original dogs only)."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, shap
from itertools import combinations
from scipy.stats import kendalltau
import os
OUT = "figures/"; os.makedirs(OUT, exist_ok=True)
d = np.load("results/shap_final_values.npz", allow_pickle=True); cs, fi, X, y = d['case_shap'], d['fold_imp'], d['X'], d['y']
EN = np.array(["Sex","Brachycephalic breed","Body weight (kg)","Body condition score","Age (years)","ASA status","Respiratory signs","Soft palate elongation",
      "Morphological change","Anesthesia duration (min)","Hydromorphone (mg/kg)","RMK","Propofol (mg/kg)","Alfaxalone (mg/kg)","Hypotension","Hypertension",
      "Hypercapnia","Bronchospasm","Bradycardia","Hypothermia","Intra-anesthetic hypoxemia","Intra-anesthetic hypercapnia","Position: right lateral",
      "Position: left lateral","Position: ventro-dorsal","Position: dorso-ventral","Dynamic compliance (mL/cmH$_2$O/kg)","Tidal volume (mL)",
      "Peak inspiratory pressure (cmH$_2$O)","Time post induction (min)"])
BLUE, ORG, TXT, GRID = '#257de0', '#f47230', '#191919', '#E6E6E6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#BBBBBB',
                     'text.color': TXT, 'axes.labelcolor': TXT})
case_mean = cs.mean(0); imp = fi.mean(0); order = np.argsort(-imp)
lo, hi = np.percentile(fi, 2.5, axis=0), np.percentile(fi, 97.5, axis=0)
def letter(ax, s, x=-0.12, y=1.04): ax.text(x, y, s, transform=ax.transAxes, fontsize=14, fontweight='bold')

# ---------------- Fig 4
fig = plt.figure(figsize=(14, 11.5)); g = fig.add_gridspec(2, 1, height_ratios=[1.45, 1], hspace=0.32)
t = g[0].subgridspec(1, 2, width_ratios=[1, 1.15], wspace=0.55)
ax = fig.add_subplot(t[0]); top = order[:15][::-1]
ax.barh(range(15), imp[top], xerr=[imp[top] - lo[top], hi[top] - imp[top]], color=BLUE, height=0.58, error_kw={'ecolor': '#7F7F7F', 'lw': 0.9, 'capsize': 2})
ax.set_yticks(range(15)); ax.set_yticklabels(EN[top], fontsize=8.5); ax.set_xlabel("Mean |SHAP value|\n(mean and 2.5th-97.5th percentile over 100 fits)")
ax.xaxis.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True); letter(ax, "a", -0.62)
ax = fig.add_subplot(t[1]); plt.sca(ax)
shap.summary_plot(case_mean, X, feature_names=[s.replace('$_2$', '2') for s in EN], max_display=15, show=False, plot_size=None)
ax.set_xlabel("SHAP value (averaged over the repetitions in which the dog was held out)", fontsize=8.5); ax.tick_params(axis='y', labelsize=8.5); letter(ax, "b", -0.55)
sub = g[1].subgridspec(1, 4, wspace=0.28); feat = [29, 4, 9, 26]
for k, j in enumerate(feat):
    ax = fig.add_subplot(sub[k]); xv, sv = X[:, j], case_mean[:, j]; o = np.argsort(xv)
    ax.scatter(xv[y == 0], sv[y == 0], s=14, c='#8FA3BF', alpha=0.8, edgecolors='none', zorder=2, label='No hypoxemia')
    ax.scatter(xv[y == 1], sv[y == 1], s=26, c=ORG, edgecolors='white', linewidth=0.5, zorder=3, label='Hypoxemia (n = 15)')
    w = 15; ma = np.convolve(sv[o], np.ones(w) / w, mode='valid'); xm = np.convolve(xv[o], np.ones(w) / w, mode='valid')
    ax.plot(xm, ma, color=BLUE, lw=2.2, zorder=4); ax.axhline(0, color='#888888', lw=0.8, ls='--', zorder=1)
    ax.set_xlabel(EN[j]); ax.set_ylabel("SHAP value" if k == 0 else ""); ax.yaxis.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.set_ylim(case_mean[:, feat].min() - 0.15, case_mean[:, feat].max() + 0.15)
    if k == 0: letter(ax, "c", -0.3)
    if k == 1: ax.legend(frameon=False, loc='upper left', fontsize=7.5)
plt.savefig(OUT + "Fig4.png", dpi=200, bbox_inches='tight'); plt.savefig(OUT + "fig4.pdf", bbox_inches='tight'); plt.close()

# ---------------- Fig 5
fr = fi.reshape(20, 5, -1)
taus = np.array([kendalltau(fr[s, a], fr[s, b])[0] for s in range(20) for a, b in combinations(range(5), 2)])
freq = np.zeros(fi.shape[1])
for v in fi: freq[np.argsort(-v)[:5]] += 1
freq = 100 * freq / len(fi); fo = np.argsort(-freq)[:8][::-1]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={'width_ratios': [1, 1.25], 'wspace': 0.65})
a1.hist(taus, bins=15, color='#8FA3BF', edgecolor='white'); a1.axvline(taus.mean(), ymax=0.8, color=BLUE, lw=2.2)
a1.set_xlabel("Kendall's $\\tau$ between two folds of the same repetition"); a1.set_ylabel("Number of fold pairs (n = 200)"); a1.set_ylim(0, 38)
a1.text(0.97, 0.97, f"mean $\\tau$ = {taus.mean():.3f}, SD = {taus.std():.3f}\n(descriptive only)", transform=a1.transAxes, va='top', ha='right', fontsize=8.5, color='#444444')
a2.barh(range(len(fo)), freq[fo], color=BLUE, height=0.58); a2.set_yticks(range(len(fo))); a2.set_yticklabels(EN[fo])
for r, j in enumerate(fo): a2.text(freq[j] + 1.5, r, f"{freq[j]:.0f}%", va='center', fontsize=8.5, color='#444444')
a2.set_xlim(0, 112); a2.set_xticks([0, 20, 40, 60, 80, 100]); a2.set_xlabel("Frequency in the top 5 across 100 model fits (%)"); a2.xaxis.grid(True, color=GRID, lw=0.7); a2.set_axisbelow(True)
fig.canvas.draw(); rend = fig.canvas.get_renderer(); ytop = max(a.get_position().y1 for a in (a1, a2)) + 0.03
for a, lt in ((a1, "a"), (a2, "b")):
    x0 = a.get_tightbbox(rend).transformed(fig.transFigure.inverted()).x0
    fig.text(x0, ytop, lt, fontsize=14, fontweight='bold', va='bottom', ha='left')
plt.savefig(OUT + "Fig5.png", dpi=250, bbox_inches='tight'); plt.savefig(OUT + "Fig5.pdf", bbox_inches='tight'); plt.close()
print("mean tau %.3f sd %.3f n=%d" % (taus.mean(), taus.std(), len(taus)))
print({str(EN[j]): round(float(freq[j])) for j in np.argsort(-freq)[:6]})
print({str(EN[j]): round(float(imp[j]), 2) for j in order[:8]})
